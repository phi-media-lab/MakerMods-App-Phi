"""Bimanual SO101 leader plugin for LeRobot 0.4.x."""

import logging
import time
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig
from lerobot.teleoperators.teleoperator import Teleoperator

logger = logging.getLogger(__name__)


def _disconnect_quietly(device: Any) -> None:
    try:
        device.disconnect()
    except Exception:
        logger.exception("Failed to disconnect %s cleanly", device)


def _connect_with_retry(device: Any, calibrate: bool, attempts: int = 3) -> None:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            device.connect(calibrate)
            return
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Failed to connect %s on attempt %s/%s: %s",
                device,
                attempt,
                attempts,
                exc,
            )
            _disconnect_quietly(device)
            time.sleep(0.5)
    if last_error is not None:
        raise last_error


@TeleoperatorConfig.register_subclass("bi_so101_leader")
@dataclass
class BiSO101LeaderConfig(TeleoperatorConfig):
    left_arm_port: str
    right_arm_port: str
    left_arm_use_degrees: bool = False
    right_arm_use_degrees: bool = False


class BiSO101Leader(Teleoperator):
    """Bimanual SO101 leader arms."""

    config_class = BiSO101LeaderConfig
    name = "bi_so101_leader"

    def __init__(self, config: BiSO101LeaderConfig):
        super().__init__(config)
        self.config = config

        left_arm_config = SO101LeaderConfig(
            id=f"{config.id}_left" if config.id else None,
            calibration_dir=config.calibration_dir,
            port=config.left_arm_port,
            use_degrees=config.left_arm_use_degrees,
        )
        right_arm_config = SO101LeaderConfig(
            id=f"{config.id}_right" if config.id else None,
            calibration_dir=config.calibration_dir,
            port=config.right_arm_port,
            use_degrees=config.right_arm_use_degrees,
        )

        self.left_arm = SO101Leader(left_arm_config)
        self.right_arm = SO101Leader(right_arm_config)

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {f"left_{motor}.pos": float for motor in self.left_arm.bus.motors} | {
            f"right_{motor}.pos": float for motor in self.right_arm.bus.motors
        }

    @cached_property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.left_arm.is_connected and self.right_arm.is_connected

    def connect(self, calibrate: bool = True) -> None:
        try:
            _connect_with_retry(self.left_arm, calibrate)
            _connect_with_retry(self.right_arm, calibrate)
        except Exception:
            _disconnect_quietly(self.left_arm)
            _disconnect_quietly(self.right_arm)
            raise

    @property
    def is_calibrated(self) -> bool:
        return self.left_arm.is_calibrated and self.right_arm.is_calibrated

    def calibrate(self) -> None:
        self.left_arm.calibrate()
        self.right_arm.calibrate()

    def configure(self) -> None:
        self.left_arm.configure()
        self.right_arm.configure()

    def setup_motors(self) -> None:
        self.left_arm.setup_motors()
        self.right_arm.setup_motors()

    def get_action(self) -> dict[str, float]:
        action_dict = {}
        left_action = self.left_arm.get_action()
        action_dict.update({f"left_{key}": value for key, value in left_action.items()})

        right_action = self.right_arm.get_action()
        action_dict.update({f"right_{key}": value for key, value in right_action.items()})

        return action_dict

    def send_feedback(self, feedback: dict[str, float]) -> None:
        left_feedback = {
            key.removeprefix("left_"): value
            for key, value in feedback.items()
            if key.startswith("left_")
        }
        right_feedback = {
            key.removeprefix("right_"): value
            for key, value in feedback.items()
            if key.startswith("right_")
        }

        if left_feedback:
            self.left_arm.send_feedback(left_feedback)
        if right_feedback:
            self.right_arm.send_feedback(right_feedback)

    def disconnect(self) -> None:
        self.left_arm.disconnect()
        self.right_arm.disconnect()
