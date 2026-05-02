"""Teleoperation API endpoints."""

import asyncio
import json

from fastapi import APIRouter, HTTPException

from backend.models.system import ProcessStatus
from backend.models.teleoperation import TeleoperationRequest, TeleoperationResponse
from backend.services.config_manager import ConfigManager
from backend.services.port_lock_manager import PortInUseError, port_lock_manager
from backend.services.process_manager import process_manager

router = APIRouter()
config_manager = ConfigManager()


def _bimanual_base_id(base_id: str | None, default: str, arm: str) -> str:
    return f"{base_id or default}_{arm}"


def build_teleoperation_command(config, display_data: bool = True, arm: str = "both") -> list[str]:
    """Build teleoperation command from config."""
    if config.mode == "bimanual":
        bi = config.bimanual
        if arm in {"left", "right"}:
            follower_port = bi.left_follower_port if arm == "left" else bi.right_follower_port
            leader_port = bi.left_leader_port if arm == "left" else bi.right_leader_port
            return [
                "lerobot-teleoperate",
                "--robot.type=so101_follower",
                f"--robot.port={follower_port}",
                f"--robot.id={_bimanual_base_id(bi.follower_id, 'bimanual_follower', arm)}",
                "--teleop.type=so101_leader",
                f"--teleop.port={leader_port}",
                f"--teleop.id={_bimanual_base_id(bi.leader_id, 'bimanual_leader', arm)}",
                f"--display_data={str(display_data).lower()}",
            ]

        # lerobot's bimanual wrappers derive sub-arm IDs by appending _left/_right
        # to the base id (e.g. id="follower" → left_id="follower_left").
        # The config stores per-arm calibration IDs, so we use the follower_id
        # field as the base id passed to --robot.id / --teleop.id.
        return [
            "lerobot-teleoperate",
            "--robot.type=bi_so101_follower",
            f"--robot.left_arm_port={bi.left_follower_port}",
            f"--robot.right_arm_port={bi.right_follower_port}",
            f"--robot.id={bi.follower_id or 'bimanual_follower'}",
            "--teleop.type=bi_so101_leader",
            f"--teleop.left_arm_port={bi.left_leader_port}",
            f"--teleop.right_arm_port={bi.right_leader_port}",
            f"--teleop.id={bi.leader_id or 'bimanual_leader'}",
            f"--display_data={str(display_data).lower()}",
        ]
    else:
        sa = config.single_arm
        return [
            "lerobot-teleoperate",
            "--robot.type=so101_follower",
            f"--robot.port={sa.follower_port}",
            f"--robot.id={sa.follower_id or 'single_follower'}",
            "--teleop.type=so101_leader",
            f"--teleop.port={sa.leader_port}",
            f"--teleop.id={sa.leader_id or 'single_leader'}",
            f"--display_data={str(display_data).lower()}",
        ]


def _extract_ports(config, arm: str = "both") -> list[str]:
    """Extract all serial ports from the current config."""
    if config.mode == "bimanual":
        bi = config.bimanual
        if arm == "left":
            return [p for p in [bi.left_follower_port, bi.left_leader_port] if p]
        if arm == "right":
            return [p for p in [bi.right_follower_port, bi.right_leader_port] if p]
        return [p for p in [
            bi.left_follower_port, bi.right_follower_port,
            bi.left_leader_port, bi.right_leader_port,
        ] if p]
    else:
        sa = config.single_arm
        return [p for p in [sa.follower_port, sa.leader_port] if p]


@router.post("/start", response_model=TeleoperationResponse)
async def start_teleoperation(request: TeleoperationRequest):
    """Start teleoperation."""
    ports = []
    try:
        config = config_manager.load_config()

        # Validate config
        if config.mode == "bimanual":
            required_ports = _extract_ports(config, request.arm)
            required_count = 4 if request.arm == "both" else 2
            if len(required_ports) != required_count:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Bimanual mode requires all four ports to be configured"
                        if request.arm == "both"
                        else f"Bimanual {request.arm} arm teleoperation requires that side's follower and leader ports"
                    ),
                )
        else:
            if not all([config.single_arm.follower_port, config.single_arm.leader_port]):
                raise HTTPException(
                    status_code=400, detail="Single arm mode requires both follower and leader ports"
                )

        # Acquire port locks
        ports = _extract_ports(config, request.arm)
        try:
            await port_lock_manager.acquire(ports, owner="teleoperation", mode="subprocess")
        except PortInUseError as e:
            raise HTTPException(status_code=409, detail={"message": str(e), "owner": e.owner, "port": e.port})

        command = build_teleoperation_command(
            config,
            display_data=request.display_data,
            arm=request.arm,
        )
        env = None if request.display_data else {"RERUN": "off"}
        process_id = await process_manager.start_process(command, "teleoperation", env=env)

        # Register process→ports mapping for release on stop
        await port_lock_manager.register_process(process_id, ports)

        return TeleoperationResponse(process_id=process_id, message="Teleoperation started successfully")

    except HTTPException:
        raise
    except Exception as e:
        if ports:
            await port_lock_manager.release(ports)
        raise HTTPException(status_code=500, detail=f"Failed to start teleoperation: {e}")


@router.post("/stop/{process_id}")
async def stop_teleoperation(process_id: str):
    """Stop teleoperation."""
    try:
        success = await process_manager.stop_process(process_id)

        if not success:
            raise HTTPException(status_code=404, detail=f"Process {process_id} not found")

        # Wait for OS to release the serial ports, then release the locks
        await asyncio.sleep(0.5)
        await port_lock_manager.release_for_process(process_id)

        return {"message": "Teleoperation stopped successfully"}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to stop teleoperation: {e}")


@router.get("/status/{process_id}", response_model=ProcessStatus)
async def get_teleoperation_status(process_id: str):
    """Get teleoperation process status."""
    try:
        status = await process_manager.get_status(process_id)

        if not status:
            raise HTTPException(status_code=404, detail=f"Process {process_id} not found")

        return status

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get status: {e}")
