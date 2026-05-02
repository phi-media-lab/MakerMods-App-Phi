"""Port scanning service wrapping lerobot_find_port logic."""

import platform
from pathlib import Path
from typing import List

from backend.models.setup import PortInfo


def _get_serial_port_globs() -> List[str]:
    """Return glob patterns for serial ports under /dev, per platform.

    - macOS:
        - /dev/cu.usbmodem*   — native USB-CDC boards (e.g. Waveshare SO-ARM driver board)
        - /dev/cu.usbserial-* — FTDI USB-to-UART bridge boards
    - Linux: USB serial adapters as /dev/ttyUSB*, USB CDC ACM as /dev/ttyACM*
    """
    system = platform.system()
    if system == "Darwin":
        return ["cu.usbmodem*", "cu.usbserial-*"]
    if system == "Linux":
        return ["ttyUSB*", "ttyACM*"]
    return []


def _get_linux_serial_by_id_map() -> dict[str, str]:
    """Map resolved Linux tty device paths to stable /dev/serial/by-id links."""
    by_id_dir = Path("/dev/serial/by-id")
    if not by_id_dir.exists():
        return {}

    ports: dict[str, str] = {}
    for link in by_id_dir.iterdir():
        if not link.is_symlink():
            continue
        try:
            target = link.resolve(strict=True)
        except FileNotFoundError:
            continue
        if target.name.startswith(("ttyUSB", "ttyACM")):
            ports[str(target)] = str(link)
    return ports


class PortScannerService:
    """Service for scanning and detecting serial ports."""

    def list_ports(self) -> List[PortInfo]:
        """List available serial ports (Feetech motor controllers / SO101 leader/follower).

        On macOS returns /dev/cu.usbmodem* and /dev/cu.usbserial-*; on Linux returns /dev/ttyUSB* and /dev/ttyACM*.

        Returns:
            List of PortInfo objects.
        """
        dev = Path("/dev")
        raw_ports: List[str] = []
        for pattern in _get_serial_port_globs():
            raw_ports.extend(str(p) for p in dev.glob(pattern) if p.exists())

        if platform.system() == "Linux":
            stable_by_target = _get_linux_serial_by_id_map()
            ports = sorted(stable_by_target.values())
            ports.extend(
                port
                for port in sorted(set(raw_ports))
                if str(Path(port).resolve()) not in stable_by_target
            )
        else:
            ports = sorted(set(raw_ports))

        return [
            PortInfo(
                port=port,
                description="Feetech Motor Controller",
                hwid=None,
            )
            for port in ports
        ]

    def detect_port_change(self, ports_before: List[str], ports_after: List[str]) -> tuple[List[str], List[str]]:
        """Detect which ports were added or removed.

        Args:
            ports_before: List of ports before change.
            ports_after: List of ports after change.

        Returns:
            Tuple of (removed_ports, added_ports).
        """
        removed = [p for p in ports_before if p not in ports_after]
        added = [p for p in ports_after if p not in ports_before]

        return removed, added
