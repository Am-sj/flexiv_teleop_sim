"""Three-camera LeRobot recorder for dual Flexiv Rizon4 teleoperation."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
from queue import Full, Queue
from threading import Event, Lock, Thread
import time

import numpy as np


CAMERA_LABELS = ("top", "wrist_left", "wrist_right")
ROBOT_TYPE = "flexiv_dual_rizon4"
_STOP = object()


class RecordingError(RuntimeError):
    """Raised when camera capture or dataset writing cannot remain reliable."""


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    captured_at: float
    sequence: int


def list_realsense_cameras():
    """Print attached RealSense model names and serial numbers without opening robots."""
    rs = import_module("pyrealsense2")
    devices = rs.context().query_devices()
    if not devices:
        print("No RealSense cameras found")
        return 1
    for device in devices:
        print(f"{device.get_info(rs.camera_info.name)}\t"
              f"{device.get_info(rs.camera_info.serial_number)}")
    return 0


class _RealSenseCamera:
    def __init__(self, rs, label, serial, model, width, height, fps):
        self.rs = rs
        self.label = label
        self.serial = serial
        self.model = model
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = rs.pipeline()
        self.stop_event = Event()
        self.first_frame = Event()
        self.lock = Lock()
        self.latest_frame = None
        self.error = None
        self.thread = None

    def start(self):
        config = self.rs.config()
        config.enable_device(self.serial)
        config.enable_stream(
            self.rs.stream.color, self.width, self.height, self.rs.format.rgb8, self.fps
        )
        profile = self.pipeline.start(config)
        device_name = profile.get_device().get_info(self.rs.camera_info.name)
        if self.model not in device_name.upper():
            self.pipeline.stop()
            raise RecordingError(
                f"Camera {self.label} serial {self.serial} is {device_name!r}, "
                f"expected a {self.model}"
            )
        self.thread = Thread(target=self._capture_loop, name=f"camera-{self.label}", daemon=True)
        self.thread.start()

    def _capture_loop(self):
        try:
            while not self.stop_event.is_set():
                frames = self.pipeline.wait_for_frames(timeout_ms=1000)
                color = frames.get_color_frame()
                if not color:
                    continue
                image = np.asanyarray(color.get_data())
                expected_shape = (self.height, self.width, 3)
                if image.shape != expected_shape or image.dtype != np.uint8:
                    raise RecordingError(
                        f"{self.label} returned {image.shape}/{image.dtype}, "
                        f"expected {expected_shape}/uint8"
                    )
                captured_at = time.monotonic()
                frame = CameraFrame(image.copy(), captured_at,
                                    1 if self.latest_frame is None
                                    else self.latest_frame.sequence + 1)
                with self.lock:
                    self.latest_frame = frame
                self.first_frame.set()
        except Exception as exc:
            if not self.stop_event.is_set():
                self.error = exc
                self.first_frame.set()

    def latest(self):
        if self.error is not None:
            raise RecordingError(f"{self.label} camera failed: {self.error}") from self.error
        with self.lock:
            frame = self.latest_frame
        if frame is None:
            raise RecordingError(f"{self.label} camera has not produced a frame")
        return frame

    def close(self):
        self.stop_event.set()
        try:
            self.pipeline.stop()
        except Exception:
            pass
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            if self.thread.is_alive():
                print(f"[WARN] {self.label} camera thread did not stop")


class RealSenseCameraRig:
    def __init__(self, serials, width=640, height=480, fps=30, startup_timeout=8.0):
        if set(serials) != set(CAMERA_LABELS):
            raise ValueError(f"Camera serials must define exactly {CAMERA_LABELS}")
        if len(set(serials.values())) != len(CAMERA_LABELS):
            raise ValueError("Each RealSense camera must have a distinct serial number")
        if any(not isinstance(value, str) or not value.strip() for value in serials.values()):
            raise ValueError("RealSense camera serial numbers must not be empty")
        if width <= 0 or height <= 0 or not 1 <= fps <= 60:
            raise ValueError("Camera dimensions must be positive and camera FPS must be in [1, 60]")
        self.serials = dict(serials)
        self.width = width
        self.height = height
        self.fps = fps
        self.startup_timeout = startup_timeout
        self.cameras = {}

    @staticmethod
    def _find_devices(rs):
        found = {}
        for device in rs.context().query_devices():
            serial = device.get_info(rs.camera_info.serial_number)
            found[serial] = device.get_info(rs.camera_info.name)
        return found

    def start(self):
        rs = import_module("pyrealsense2")
        found = self._find_devices(rs)
        missing = [f"{label}={serial}" for label, serial in self.serials.items()
                   if serial not in found]
        if missing:
            raise RecordingError("RealSense device(s) not found: " + ", ".join(missing))
        # Physical layout used by this dual-arm setup: one head/global D435i
        # and one D405 mounted on each wrist.
        expected_models = {"top": "D435I", "wrist_left": "D405", "wrist_right": "D405"}
        for label, serial in self.serials.items():
            name = found[serial]
            expected = expected_models[label]
            if expected not in name.upper():
                raise RecordingError(
                    f"{label} camera serial {serial} is {name!r}, expected {expected}"
                )
        try:
            for label in CAMERA_LABELS:
                camera = _RealSenseCamera(
                    rs, label, self.serials[label], expected_models[label],
                    self.width, self.height, self.fps,
                )
                self.cameras[label] = camera
                camera.start()
            deadline = time.monotonic() + self.startup_timeout
            for camera in self.cameras.values():
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not camera.first_frame.wait(remaining):
                    raise TimeoutError(f"Timed out waiting for {camera.label} camera frames")
                camera.latest()
        except Exception:
            self.close()
            raise
        for label, camera in self.cameras.items():
            print(f"[INFO] Camera {label}: {camera.model} serial={camera.serial} "
                  f"{self.width}x{self.height}@{self.fps} RGB")

    def capture(self, now, max_age, max_skew):
        frames = {label: camera.latest() for label, camera in self.cameras.items()}
        ages = {label: now - frame.captured_at for label, frame in frames.items()}
        stale = {label: age for label, age in ages.items() if age < 0 or age > max_age}
        if stale:
            raise RecordingError(
                "Camera frame stale or timestamp invalid: "
                + ", ".join(f"{label}={age:.3f}s" for label, age in stale.items())
            )
        skew = max(frame.captured_at for frame in frames.values()) - min(
            frame.captured_at for frame in frames.values()
        )
        if skew > max_skew:
            raise RecordingError(
                f"Camera capture skew {skew:.3f}s exceeds configured {max_skew:g}s"
            )
        return {f"observation.images.{label}": frame.image.copy()
                for label, frame in frames.items()}, ages

    def close(self):
        for camera in reversed(tuple(self.cameras.values())):
            camera.close()
        self.cameras.clear()


def build_dataset_features(include_grippers=True, width=640, height=480):
    joint_names = [f"{side}_joint_{index}" for side in ("left", "right")
                   for index in range(1, 8)]
    names = []
    for side in ("left", "right"):
        names.extend(f"{side}_joint_{index}" for index in range(1, 8))
        if include_grippers:
            names.append(f"{side}_gripper")
    features = {
        "observation.state": {
            "dtype": "float32", "shape": (len(names),), "names": names,
        },
        "action": {
            "dtype": "float32", "shape": (len(names),), "names": names.copy(),
        },
    }
    for label in CAMERA_LABELS:
        features[f"observation.images.{label}"] = {
            "dtype": "video", "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        }
    return features


class LeRobotRecorder:
    """Keep LeRobot video encoding and disk I/O off the robot control loop."""

    def __init__(self, *, root, repo_id, task, camera_serials, include_grippers=True,
                 record_fps=30, camera_fps=30, width=640, height=480,
                 max_camera_age=0.12, max_camera_skew=0.10,
                 min_episode_frames=2, queue_size=30, camera_rig=None,
                 dataset_class=None, resume=False):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Recording task must not be empty")
        if not 1 <= record_fps <= camera_fps <= 60:
            raise ValueError("Require 1 <= record FPS <= camera FPS <= 60")
        if not np.isfinite(max_camera_age) or max_camera_age <= 0:
            raise ValueError("Maximum camera frame age must be finite and positive")
        if not np.isfinite(max_camera_skew) or max_camera_skew <= 0:
            raise ValueError("Maximum camera skew must be finite and positive")
        if min_episode_frames < 1 or queue_size < 1:
            raise ValueError("Minimum episode frames and writer queue size must be positive")
        self.root = Path(root).expanduser()
        self.resume = resume
        self.repo_id = repo_id
        self.task = task.strip()
        self.include_grippers = include_grippers
        self.record_fps = int(record_fps)
        self.camera_fps = int(camera_fps)
        self.width = int(width)
        self.height = int(height)
        self.max_camera_age = float(max_camera_age)
        self.max_camera_skew = float(max_camera_skew)
        self.min_episode_frames = int(min_episode_frames)
        self.command_queue = Queue(maxsize=queue_size)
        self.camera_rig = camera_rig or RealSenseCameraRig(
            camera_serials, width=self.width, height=self.height, fps=self.camera_fps
        )
        self.dataset_class = dataset_class
        self.dataset = None
        self.worker = None
        self._active = False
        self._next_sample_at = 0.0
        self._error = None
        self._error_lock = Lock()
        self._closed = False

    def _check_resume(self, features):
        meta = self.root / "meta"
        info_path = meta / "info.json"
        if not info_path.is_file():
            raise RecordingError(f"--resume requires an existing local dataset: {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        for key, expected in (("codebase_version", "v3.0"), ("robot_type", ROBOT_TYPE),
                              ("fps", self.record_fps)):
            if info.get(key) != expected:
                raise RecordingError(
                    f"Cannot resume: dataset {key}={info.get(key)!r}, expected {expected!r}"
                )
        stored = info["features"]
        if {k for k in stored if k.startswith("observation.images.")} != {
                k for k in features if k.startswith("observation.images.")}:
            raise RecordingError("Cannot resume: camera keys differ")
        for key, expected in features.items():
            actual = stored.get(key, {})
            if (actual.get("dtype") != expected["dtype"]
                    or actual.get("shape") != list(expected["shape"])
                    or actual.get("names") != expected["names"]):
                raise RecordingError(f"Cannot resume: incompatible {key} shape, names or dtype")

        # Do not let missing local metadata trigger a Hub download on resume.
        count, frames = info["total_episodes"], info["total_frames"]
        if count == frames == 0 and not any(
                (self.root / path).exists() for path in ("data", "videos", "meta/episodes")):
            return 0
        if (count <= 0 or frames < count or info["total_tasks"] <= 0
                or not (meta / "tasks.parquet").is_file()
                or not (meta / "stats.json").is_file()
                or not any((meta / "episodes").glob("chunk-*/*.parquet"))):
            raise RecordingError("Cannot resume: incomplete dataset metadata; check the previous run")
        return count

    def start(self):
        features = build_dataset_features(self.include_grippers, self.width, self.height)
        if self.resume:
            count = self._check_resume(features)
        elif self.root.exists():
            raise RecordingError(
                f"{self.root} already exists. Use --resume to append or choose a new --dataset-root"
            )
        self.camera_rig.start()
        try:
            dataset_class = self.dataset_class
            if dataset_class is None:
                dataset_class = import_module(
                    "lerobot.datasets.lerobot_dataset"
                ).LeRobotDataset
            options = dict(
                repo_id=self.repo_id,
                root=self.root,
                image_writer_processes=0,
                image_writer_threads=4,
            )
            if self.resume:
                self.dataset = dataset_class.resume(**options)
                meta = self.dataset.meta
                if count and (len(meta.episodes) != count
                              or meta.episodes[-1]["episode_index"] != count - 1
                              or meta.episodes[-1]["dataset_to_index"] != meta.total_frames):
                    raise RecordingError("Cannot resume: inconsistent episode/frame counts")
                print(f"[RECORD] Resuming {count} saved episodes, {meta.total_frames} frames; "
                      f"next episode #{count + 1}")
            else:
                self.dataset = dataset_class.create(
                    **options, robot_type=ROBOT_TYPE, fps=self.record_fps,
                    features=features, use_videos=True,
                )
            self.worker = Thread(target=self._writer_loop, name="lerobot-dataset-writer",
                                  daemon=True)
            self.worker.start()
        except Exception:
            self.camera_rig.close()
            if self.dataset is not None:
                self.dataset.finalize()
            raise
        print(f"[INFO] Local LeRobot dataset: {self.root} ({self.repo_id})")
        print(f"[INFO] Task label: {self.task!r}; record FPS: {self.record_fps}")

    def _set_error(self, exc):
        with self._error_lock:
            self._error = exc

    def raise_if_failed(self):
        with self._error_lock:
            error = self._error
        if error is not None:
            raise RecordingError(f"LeRobot recording failed: {error}") from error

    def _enqueue(self, item):
        self.raise_if_failed()
        try:
            self.command_queue.put_nowait(item)
        except Full as exc:
            raise RecordingError(
                "LeRobot writer queue is full. Recording is stopping to avoid silently "
                "dropping synchronized robot or camera frames."
            ) from exc

    def handle_command(self, command):
        if command in {"s", "start"}:
            if self._active:
                print("[RECORD] An episode is already active")
                return
            self._enqueue(("begin",))
            self._active = True
            self._next_sample_at = time.monotonic()
            print("[RECORD] Episode started")
        elif command in {"e", "save"}:
            self.stop_episode(save=True)
        elif command in {"d", "discard"}:
            self.stop_episode(save=False)
        else:
            print("[RECORD] Unknown command. Use s, e, d, or q.")

    def stop_episode(self, save):
        if not self._active:
            return
        self._enqueue(("save" if save else "discard",))
        self._active = False
        print("[RECORD] Saving episode" if save else "[RECORD] Discarding episode")

    def should_sample(self):
        if not self._active:
            return False
        now = time.monotonic()
        if now < self._next_sample_at:
            return False
        self._next_sample_at = now + 1.0 / self.record_fps
        return True

    def add_frame(self, state, action):
        self.raise_if_failed()
        # An SDK read can poll the terminal and end the episode mid-sample.
        if not self._active:
            return
        now = time.monotonic()
        images, ages = self.camera_rig.capture(
            now, self.max_camera_age, self.max_camera_skew
        )
        state = np.asarray(state, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32)
        expected = 16 if self.include_grippers else 14
        if state.shape != (expected,) or action.shape != (expected,):
            raise RecordingError(
                f"Expected state/action vectors of length {expected}, "
                f"got {state.shape}/{action.shape}"
            )
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise RecordingError("State or action contains a non-finite value")
        frame = {
            "observation.state": state.copy(),
            "action": action.copy(),
            "task": self.task,
            **images,
        }
        self._enqueue(("frame", frame))
        return ages

    def _writer_loop(self):
        active = False
        frame_count = 0
        try:
            while True:
                item = self.command_queue.get()
                if item is _STOP:
                    if active:
                        self.dataset.clear_episode_buffer()
                    self.dataset.finalize()
                    return
                command = item[0]
                if command == "begin":
                    if active:
                        raise RecordingError("Writer received begin while an episode is active")
                    active = True
                    frame_count = 0
                elif command == "frame":
                    if not active:
                        raise RecordingError("Writer received a frame outside an episode")
                    self.dataset.add_frame(item[1])
                    frame_count += 1
                elif command == "save":
                    if not active:
                        continue
                    if frame_count >= self.min_episode_frames:
                        self.dataset.save_episode()
                        print(f"[RECORD] Episode saved ({frame_count} frames)")
                    else:
                        self.dataset.clear_episode_buffer()
                        print(f"[RECORD] Episode discarded ({frame_count} frames, "
                              f"minimum {self.min_episode_frames})")
                    active = False
                elif command == "discard":
                    if active:
                        self.dataset.clear_episode_buffer()
                        print(f"[RECORD] Episode discarded ({frame_count} frames)")
                        active = False
        except Exception as exc:
            self._set_error(exc)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._active = False
        try:
            if self.worker is not None and self.worker.is_alive():
                self.command_queue.put(_STOP)
                self.worker.join()
        finally:
            self.camera_rig.close()
        self.raise_if_failed()


if __name__ == "__main__":
    raise SystemExit(list_realsense_cameras())
