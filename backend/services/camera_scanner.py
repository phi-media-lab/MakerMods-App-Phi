"""Camera scanning service wrapping lerobot_find_cameras logic."""

import json
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import cv2

from backend.models.setup import CameraInfo, CameraPreview


class CameraScannerService:
    """Service for scanning and detecting cameras."""

    def __init__(self, output_dir: Optional[Path] = None):
        """Initialize CameraScannerService.

        Args:
            output_dir: Directory for storing preview images. Defaults to outputs/camera_previews.
        """
        if output_dir is None:
            # backend/services/camera_scanner.py -> services/ -> backend/ -> repo root
            repo_root = Path(__file__).parent.parent.parent
            output_dir = repo_root / "outputs" / "camera_previews"

        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _is_external_camera(camera: dict) -> bool:
        """Determine if a camera from system_profiler is an external USB camera.

        Built-in/non-external cameras include:
        - MacBook built-in cameras (FaceTime, MacBook Pro Camera, etc.)
        - iPhone Continuity cameras (model ID contains "iPhone")
        - iPad Continuity cameras (model ID contains "iPad")

        Args:
            camera: A camera dict from system_profiler SPCameraDataType JSON output.

        Returns:
            True if the camera is an external USB camera, False otherwise.
        """
        name = camera.get("_name", "").lower()
        model_id = camera.get("spcamera_model-id", "").lower()

        # Explicit built-in flag (some macOS versions)
        if camera.get("_is_builtin", "") == "yes":
            return False

        # MacBook built-in cameras
        if "macbook" in name or "facetime" in name or "built-in" in name:
            return False
        if "macbook" in model_id or "facetime" in model_id:
            return False

        # iPhone/iPad Continuity Camera
        if "iphone" in model_id or "ipad" in model_id:
            return False

        return True

    def _get_system_camera_info(self) -> List[dict]:
        """Get ordered camera list from macOS system_profiler.

        The order matches OpenCV camera indices.

        Returns:
            List of camera dicts from system_profiler, or empty list on non-macOS / errors.
        """
        if platform.system() != "Darwin":
            return []

        try:
            result = subprocess.run(
                ["system_profiler", "SPCameraDataType", "-json"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            data = json.loads(result.stdout)

            for camera_list in data.values():
                if isinstance(camera_list, list):
                    return camera_list

            return []
        except Exception:
            return []

    @staticmethod
    def _get_linux_video_properties(device: Path) -> dict[str, str]:
        """Read udev properties for a Linux V4L2 device."""
        try:
            result = subprocess.run(
                ["udevadm", "info", "--query=property", f"--name={device}"],
                capture_output=True,
                text=True,
                timeout=2,
            )
        except Exception:
            return {}

        properties = {}
        for line in result.stdout.splitlines():
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            properties[key] = value
        return properties

    @staticmethod
    def _is_builtin_linux_camera(properties: dict[str, str]) -> bool:
        """Best-effort detection for laptop built-in cameras on Linux."""
        text = " ".join(
            properties.get(key, "")
            for key in ["ID_MODEL", "ID_V4L_PRODUCT", "ID_SERIAL", "ID_VENDOR"]
        ).lower()
        return any(term in text for term in ["integrated", "built-in", "builtin"])

    def _list_linux_cameras(self, exclude_builtin: bool = False) -> List[CameraInfo]:
        """List real Linux V4L2 capture devices.

        Many USB cameras expose two /dev/video* nodes: one capture node and one
        metadata/control node. Only nodes with ID_V4L_CAPABILITIES=:capture:
        should be presented to the UI and passed to lerobot.
        """
        cameras: list[CameraInfo] = []

        def device_index(device: Path) -> int:
            match = re.search(r"video(\d+)$", device.name)
            return int(match.group(1)) if match else -1

        for device in sorted(Path("/dev").glob("video*"), key=device_index):
            index = device_index(device)
            if index < 0:
                continue

            properties = self._get_linux_video_properties(device)
            capabilities = properties.get("ID_V4L_CAPABILITIES", "")
            if ":capture:" not in capabilities:
                continue

            is_builtin = self._is_builtin_linux_camera(properties)
            if exclude_builtin and is_builtin:
                continue

            cap = cv2.VideoCapture(str(device), cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                continue

            ret, _ = cap.read()
            cap.release()
            if not ret:
                continue

            product = (
                properties.get("ID_V4L_PRODUCT")
                or properties.get("ID_MODEL")
                or f"Camera {index}"
            )
            cameras.append(
                CameraInfo(
                    index=index,
                    name=f"{product} ({device})",
                    backend="opencv",
                    is_builtin=is_builtin,
                )
            )

        return cameras

    def list_cameras(self, max_cameras: int = 10, exclude_builtin: bool = False) -> List[CameraInfo]:
        """List all available OpenCV cameras.

        Uses system_profiler only to know the total camera count (to avoid noisy
        "out of bound" errors from OpenCV), but does NOT rely on its ordering
        for naming or filtering — system_profiler order does not always match
        OpenCV index order.

        Args:
            max_cameras: Maximum number of camera indices to check.
            exclude_builtin: Ignored (kept for API compat). Filtering is done
                by the user in the frontend via MJPEG previews.

        Returns:
            List of CameraInfo objects for detected cameras.
        """
        if platform.system() == "Linux":
            return self._list_linux_cameras(exclude_builtin=exclude_builtin)

        # Use system_profiler count to limit scan range (avoids "out of bound" errors)
        system_cameras = self._get_system_camera_info()
        scan_limit = len(system_cameras) if system_cameras else max_cameras

        cameras = []

        for index in range(scan_limit):
            cap = cv2.VideoCapture(index)

            if cap.isOpened():
                ret, _ = cap.read()
                cap.release()
                if ret:
                    cameras.append(
                        CameraInfo(
                            index=index,
                            name=f"Camera {index}",
                            backend="opencv",
                            is_builtin=False,
                        )
                    )

        return cameras

    def capture_preview(
        self, camera_indices: Optional[List[int]] = None, record_time_s: float = 2.0
    ) -> Dict[int, CameraPreview]:
        """Capture preview images from cameras.

        Args:
            camera_indices: List of camera indices to capture. If None, captures all detected cameras.
            record_time_s: Time to wait before capturing image (for camera to warm up).

        Returns:
            Dictionary mapping camera index to CameraPreview.
        """
        import time

        # Clear old previews
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Detect cameras if not specified
        if camera_indices is None:
            detected = self.list_cameras()
            camera_indices = [cam.index for cam in detected]

        previews = {}

        for index in camera_indices:
            cap = cv2.VideoCapture(index)

            if not cap.isOpened():
                continue

            # Wait for camera to warm up
            time.sleep(record_time_s)

            # Capture frame
            ret, frame = cap.read()

            if ret:
                image_path = self.output_dir / f"camera_{index}.jpg"
                cv2.imwrite(str(image_path), frame)

                previews[index] = CameraPreview(
                    index=index,
                    image_path=str(image_path),
                    image_url=f"/api/setup/cameras/preview/{index}",  # Relative URL
                )

            cap.release()

        return previews
