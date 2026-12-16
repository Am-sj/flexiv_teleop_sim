"""Control two Flexiv Rizon4 robots from two UArm leaders.

This entrypoint targets flexivrdk 1.9.3 (robot software v3.11.2).
No robot is enabled and no fault is cleared by this program.
"""

import argparse
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as distribution_version
import os
from pathlib import Path
from queue import Empty, Full, Queue
import re
import select
import signal
import sys
from threading import Event, Thread
import time

import numpy as np
import serial

try:
    from lerobot_recording import LeRobotRecorder
except ImportError:  # Importing the teleop module should not require LeRobot.
    LeRobotRecorder = None


SIDES = ("left", "right")
REQUIRED_RDK_VERSION = "1.9.3"
BAUDRATE = 115200
NUM_SERVOS = 8
PWM_MIN = 500
PWM_MAX = 2500
ANGLE_RANGE_DEG = 270
TRIGGER_PRESS_ANGLE = np.deg2rad(-40.0)
TRIGGER_RELEASE_ANGLE = np.deg2rad(-30.0)
JOINT_SIGNS = np.array([1, -1, 1, 1, 1, 1, 1], dtype=np.float64)
# Hard joint stops copied from mani_skill/assets/robots/flexiv_rizon4/rizon4.urdf.
RIZON4_Q_MIN = np.array(
    [-2.8798, -2.3562, -3.0543, -1.9548, -3.0543, -1.4835, -3.0543],
    dtype=np.float64,
)
RIZON4_Q_MAX = np.array(
    [2.8798, 2.3562, 3.0543, 2.7751, 3.0543, 4.6251, 3.0543],
    dtype=np.float64,
)
RIZON4_QD_MAX = np.array(
    [2.0944, 2.0944, 2.4435, 2.4435, 4.8869, 4.8869, 4.8869],
    dtype=np.float64,
)
MAX_JOINT_OFFSET = 1.0
DEFAULT_MAX_JOINT_VELOCITY = 0.5
DEFAULT_MAX_JOINT_ACCELERATION = 1.0
ZERO_VEL = [0.0] * 7
GRIPPER_VELOCITY = 0.05
GRIPPER_FORCE = 20.0
PRAD_COMMAND_RE = re.compile(r"#([0-9]{3})PRAD!")
ANGLE_FRAME_RE = re.compile(r"#([0-9]{3})P([0-9]{4})!")


@dataclass(frozen=True)
class LeaderSample:
    offsets: np.ndarray
    captured_at: float
    sequence: int


class _StopRequested(RuntimeError):
    """An intentional shutdown, distinct from an acquisition failure."""


def _validate_options(**values):
    for name, value in values.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and positive")
        if name in {"rate", "leader_rate"} and not 0.1 <= value <= 100.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in [0.1, 100] Hz")


def _require_linux():
    if sys.platform != "linux":
        raise RuntimeError("dual_teleop_real.py requires Linux; Windows is not supported")


def load_flexiv_rdk():
    """Load only the user-approved Flexiv RDK API line."""
    try:
        installed_version = distribution_version("flexivrdk")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            f"Install flexivrdk=={REQUIRED_RDK_VERSION} in this Python environment"
        ) from exc
    if installed_version != REQUIRED_RDK_VERSION:
        raise RuntimeError(
            f"This entrypoint requires flexivrdk=={REQUIRED_RDK_VERSION}; "
            f"found {installed_version}. RDK 2.x is not supported."
        )
    import flexivrdk
    return flexivrdk


class SerialLeader:
    """Own one UArm serial port and publish calibrated angle offsets."""

    def __init__(self, side, port, rate, stop_event, errors, debug_angles=False,
                 serial_timeout=0.025):
        _require_linux()
        _validate_options(leader_rate=rate, serial_timeout=serial_timeout)
        self.side = side
        self.port = port
        self.rate = rate
        self.stop_event = stop_event
        self.errors = errors
        self.debug_angles = debug_angles
        self.serial_timeout = float(serial_timeout)
        self._rx_buffer = bytearray()
        self._sequence = 0
        self._closed = False
        self._cancel_requested = False
        self._last_debug = float("-inf")
        self.calibration_requested = Event()
        self.calibration_ready = Event()
        self.calibrated = Event()
        self.samples = Queue(maxsize=1)
        self.calibration_candidate = None
        self.zero_angles = None
        if self.stop_event.is_set():
            raise _StopRequested("Stopped before opening UArm serial ports")
        options = dict(timeout=min(0.005, self.serial_timeout),
                       write_timeout=self.serial_timeout, exclusive=True)
        self.ser = None
        self.thread = Thread(target=self._loop, name=f"{side}-uarm-serial", daemon=True)
        try:
            self.ser = serial.Serial(port, BAUDRATE, **options)
            self._init_servos()
        except BaseException:
            self.close()
            raise

    def _init_servos(self):
        self.send_command("#000PVER!")
        for index in range(NUM_SERVOS):
            self.send_command("#000PCSK!")
            self.send_command(f"#{index:03d}PULK!")

    def send_command(self, command):
        if self.stop_event.is_set():
            raise _StopRequested(f"{self.side} serial acquisition stopped")
        query = PRAD_COMMAND_RE.fullmatch(command)
        if query is None and not (
                command == "#000PVER!" or command == "#000PCSK!"
                or re.fullmatch(r"#[0-9]{3}PULK!", command)):
            raise ValueError(f"Unsupported UArm command: {command!r}")
        if query is not None:
            # The protocol has no request ID. Discard bytes left before this query;
            # a timed-out query is fatal and is never retried on this connection.
            self._rx_buffer.clear()
            self.ser.reset_input_buffer()
        deadline = time.monotonic() + self.serial_timeout
        encoded = command.encode("ascii")
        if self.stop_event.is_set():
            raise _StopRequested(f"{self.side} serial acquisition stopped")
        written = self.ser.write(encoded)
        if written is not None and written != len(encoded):
            raise OSError(f"{self.side} UArm serial write was incomplete")
        if query is None:
            # PCSK/PULK have no required ACK. Preserve their original order/count
            # and their original initialization-only pacing. PVER is informational.
            if self.stop_event.wait(0.008):
                raise _StopRequested(f"{self.side} serial initialization stopped")
            return ""
        expected_servo = int(query.group(1))
        while not self.stop_event.is_set():
            if time.monotonic() >= deadline:
                break
            while b"!" in self._rx_buffer:
                end = self._rx_buffer.index(b"!") + 1
                frame = bytes(self._rx_buffer[:end]).strip(b"\r\n")
                del self._rx_buffer[:end]
                channel = re.match(rb"#([0-9]{3})", frame)
                if channel is None or int(channel.group(1)) != expected_servo:
                    continue
                try:
                    text = frame.decode("ascii")
                except UnicodeDecodeError as exc:
                    raise ValueError(
                        f"{self.side} servo {expected_servo:03d}: "
                        f"invalid non-ASCII response {frame!r}"
                    ) from exc
                if ANGLE_FRAME_RE.fullmatch(text) is None:
                    raise ValueError(
                        f"{self.side} servo {expected_servo:03d}: invalid response {frame!r}"
                    )
                if time.monotonic() >= deadline:
                    break
                return text
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self.ser.timeout = min(0.005, remaining)
            waiting = self.ser.in_waiting
            chunk = self.ser.read(max(1, min(waiting, 4096)))
            if chunk:
                self._rx_buffer.extend(chunk)
                if len(self._rx_buffer) > 4096:
                    raise ValueError(f"{self.side} UArm response buffer overflow")
        if self.stop_event.is_set():
            raise _StopRequested(f"{self.side} serial acquisition stopped")
        raise TimeoutError(
            f"{self.side} UArm servo {expected_servo:03d}: "
            f"no complete matching reply within {self.serial_timeout:g}s"
        )

    def read_angles(self):
        angles = []
        for index in range(NUM_SERVOS):
            response = self.send_command(f"#{index:03d}PRAD!")
            match = ANGLE_FRAME_RE.fullmatch(response)
            if match is None or int(match.group(1)) != index:
                raise ValueError(
                    f"{self.side} UArm servo {index:03d}: invalid response {response!r}"
                )
            pwm = int(match.group(2))
            if not PWM_MIN <= pwm <= PWM_MAX:
                raise ValueError(f"{self.side} servo {index:03d}: PWM out of range: {pwm}")
            angles.append((pwm - PWM_MIN) / (PWM_MAX - PWM_MIN) * ANGLE_RANGE_DEG)
        result = np.asarray(angles, dtype=np.float64)
        if result.shape != (NUM_SERVOS,) or not np.isfinite(result).all():
            raise ValueError(f"{self.side} UArm returned invalid angles")
        return result

    def request_calibration(self):
        if not self.calibrated.is_set():
            self.calibration_requested.set()

    def commit_calibration(self):
        if not self.calibration_ready.is_set() or self.calibration_candidate is None:
            raise RuntimeError(f"{self.side} calibration read is not ready")
        self.zero_angles = self.calibration_candidate.copy()
        self.calibrated.set()

    def latest(self):
        try:
            return self.samples.get_nowait()
        except Empty:
            return None

    def _publish(self, offsets, captured_at=None):
        offsets = np.asarray(offsets, dtype=np.float64).copy()
        if offsets.shape != (NUM_SERVOS,) or not np.isfinite(offsets).all():
            raise ValueError(f"{self.side} UArm produced invalid calibrated offsets")
        captured_at = time.monotonic() if captured_at is None else float(captured_at)
        if not np.isfinite(captured_at):
            raise ValueError(f"{self.side} UArm produced an invalid capture time")
        offsets.setflags(write=False)
        self._sequence += 1
        sample = LeaderSample(offsets, captured_at, self._sequence)
        try:
            self.samples.put_nowait(sample)
        except Full:
            self.latest()
            self.samples.put_nowait(sample)

    def _loop(self):
        try:
            while not self.stop_event.is_set():
                tick = time.monotonic()
                if not self.calibrated.is_set():
                    if self.calibration_ready.is_set():
                        self.stop_event.wait(0.02)
                        continue
                    if not self.calibration_requested.wait(0.1):
                        continue
                    self.calibration_requested.clear()
                    if self.stop_event.is_set():
                        break
                    self.calibration_candidate = self.read_angles()
                    self.calibration_ready.set()
                    print(f"[INFO] {self.side}: calibration sample ready")
                else:
                    # Conservatively age the entire frame from its oldest joint.
                    captured_at = time.monotonic()
                    offsets = np.radians(self.read_angles() - self.zero_angles)
                    if not np.isfinite(offsets).all():
                        raise ValueError(f"{self.side} UArm produced non-finite offsets")
                    self._publish(offsets, captured_at=captured_at)
                    if self.debug_angles and time.monotonic() - self._last_debug >= 1.0:
                        self._last_debug = time.monotonic()
                        values = " ".join(f"{v:+.1f}" for v in np.degrees(offsets))
                        print(f"[ANGLES] {self.side} (deg): {values}")
                self.stop_event.wait(max(0.0, 1.0 / self.rate - (time.monotonic() - tick)))
        except _StopRequested:
            pass
        except Exception as exc:
            if (self._cancel_requested and self.stop_event.is_set()
                    and isinstance(exc, (OSError, serial.SerialException))):
                # Only close()-initiated I/O cancellation is expected here.
                # A shared stop event alone must not hide an acquisition fault.
                return
            self.errors.put((self.side, exc))
            self.stop_event.set()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        if self.ser is None:
            return
        # Cancel before joining so a pending read/write does not delay shutdown.
        self._cancel_requested = True
        for method_name in ("cancel_read", "cancel_write"):
            try:
                getattr(self.ser, method_name)()
            except (AttributeError, OSError, serial.SerialException) as exc:
                print(f"[WARN] {self.side} {method_name}: {exc}", file=sys.stderr)
        if self.thread.ident is not None:
            self.thread.join(timeout=0.5)
        if self.ser.is_open:
            self.ser.close()
        if self.thread.is_alive():
            self.thread.join(timeout=0.5)
            if self.thread.is_alive():
                print(f"[WARN] {self.side} UArm thread did not stop", file=sys.stderr)


class ArmMapping:
    """Map one leader's relative joint motion and trigger hysteresis."""

    def __init__(self, initial, max_offset=MAX_JOINT_OFFSET,
                 q_min=None, q_max=None, joint_signs=None):
        self.initial = np.asarray(initial, dtype=np.float64).copy()
        self.q_min = np.asarray(
            RIZON4_Q_MIN if q_min is None else q_min, dtype=np.float64
        ).copy()
        self.q_max = np.asarray(
            RIZON4_Q_MAX if q_max is None else q_max, dtype=np.float64
        ).copy()
        if self.initial.shape != (7,) or not np.isfinite(self.initial).all():
            raise ValueError("Rizon4 baseline must contain seven finite joint positions")
        if (self.q_min.shape != (7,) or self.q_max.shape != (7,)
                or not np.isfinite(self.q_min).all() or not np.isfinite(self.q_max).all()
                or np.any(self.q_min >= self.q_max)
                or np.any(self.initial < self.q_min) or np.any(self.initial > self.q_max)):
            raise ValueError("Rizon4 must report valid absolute joint position limits")
        if not np.isfinite(max_offset) or max_offset <= 0:
            raise ValueError("max joint offset must be finite and positive")
        self.max_offset = float(max_offset)
        self.joint_signs = np.asarray(
            JOINT_SIGNS if joint_signs is None else joint_signs, dtype=np.float64
        ).copy()
        if (self.joint_signs.shape != (7,)
                or not np.isfinite(self.joint_signs).all()
                or np.any(np.abs(self.joint_signs) != 1)):
            raise ValueError("Joint signs must contain seven finite +1/-1 values")
        self.closed = False
        self.pressed = False

    def convert(self, offsets):
        offsets = np.asarray(offsets, dtype=np.float64)
        if offsets.shape != (8,) or not np.isfinite(offsets).all():
            raise ValueError("Expected eight finite calibrated UArm offsets")
        target = self.convert_joints(offsets)
        return target, self.update_trigger(offsets[7])

    def convert_joints(self, offsets):
        offsets = np.asarray(offsets, dtype=np.float64)
        if offsets.shape != (8,) or not np.isfinite(offsets).all():
            raise ValueError("Expected eight finite calibrated UArm offsets")
        joint_offsets = np.clip(offsets[:7] * self.joint_signs,
                                -self.max_offset, self.max_offset)
        return np.clip(self.initial + joint_offsets, self.q_min, self.q_max)

    def update_trigger(self, trigger_offset):
        if not np.isfinite(trigger_offset):
            raise ValueError("Trigger offset must be finite")
        if not self.pressed and trigger_offset <= TRIGGER_PRESS_ANGLE:
            self.closed = not self.closed
            self.pressed = True
            return True
        if self.pressed and trigger_offset >= TRIGGER_RELEASE_ANGLE:
            self.pressed = False
        return False


class DualRealTeleoperator:
    """Coordinate two existing/operational Rizon4 robots and two UArm leaders."""

    def __init__(self, left_robot_sn, right_robot_sn, left_port, right_port,
                 left_gripper_name=None, right_gripper_name=None,
                 rate=50.0, max_joint_offset=MAX_JOINT_OFFSET,
                 max_joint_velocity=DEFAULT_MAX_JOINT_VELOCITY,
                 max_joint_acceleration=DEFAULT_MAX_JOINT_ACCELERATION,
                 grippers=True, init_grippers=False, debug_angles=False, rdk=None, *,
                 leader_rate=50.0, serial_timeout=0.025, sample_timeout=0.25,
                 first_sample_timeout=2.0, max_sample_skew=0.1,
                 start_tolerance=0.05, max_joint_step=0.35, stop_event=None,
                 left_tool_name=None, right_tool_name=None, recorder=None):
        _require_linux()
        for label, value in (("left_robot_sn", left_robot_sn),
                             ("right_robot_sn", right_robot_sn),
                             ("left_port", left_port), ("right_port", right_port)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label.replace('_', '-')} must not be empty")
        if left_robot_sn.strip() == right_robot_sn.strip():
            raise ValueError("Left and right robot serial numbers must differ")
        if Path(left_port).resolve() == Path(right_port).resolve():
            raise ValueError("Left and right UArms require different serial ports")
        if grippers and (not left_gripper_name or not left_gripper_name.strip()
                         or not right_gripper_name or not right_gripper_name.strip()):
            raise ValueError(
                "Both full Flexiv Elements device names are required when "
                "gripper control is enabled"
            )
        if init_grippers and not grippers:
            raise ValueError("--init-grippers cannot be combined with --no-grippers")
        for name in (left_tool_name, right_tool_name):
            if name is not None and not name.strip():
                raise ValueError("Tool names must not be empty")
        _validate_options(
            rate=rate, leader_rate=leader_rate, serial_timeout=serial_timeout,
            sample_timeout=sample_timeout, first_sample_timeout=first_sample_timeout,
            max_sample_skew=max_sample_skew, start_tolerance=start_tolerance,
            max_joint_step=max_joint_step, max_joint_offset=max_joint_offset,
            max_joint_velocity=max_joint_velocity,
            max_joint_acceleration=max_joint_acceleration,
        )
        if 1.0 / leader_rate >= sample_timeout:
            raise ValueError("1 / --leader-rate must be less than --sample-timeout")
        self.stop_event = Event() if stop_event is None else stop_event
        self.errors = Queue()
        self._closed = False
        self._warnings = {}
        self._stdin_buffer = ""
        self._stdin_eof = False
        self._start_confirmed_at = None
        self._start_samples = {}
        self.robots = {}
        self.leaders = {}
        self.grippers = {}
        self.tools = {}
        self.gripper_params = {}
        self.mappings = {}
        self._trigger_sequences = {}
        self._pending_gripper_targets = {side: [] for side in SIDES}
        self.joint_limits = {}
        self.max_vel = {}
        self.control_modes = set()
        self.commanded_grippers = set()
        self.grippers_enabled = grippers
        self.init_grippers = init_grippers
        self.gripper_names = dict(left=left_gripper_name, right=right_gripper_name)
        self.tool_names = dict(left=left_tool_name or left_gripper_name,
                               right=right_tool_name or right_gripper_name)
        self.rate = float(rate)
        self.leader_rate = float(leader_rate)
        self.serial_timeout = float(serial_timeout)
        self.sample_timeout = float(sample_timeout)
        self.first_sample_timeout = float(first_sample_timeout)
        self.max_sample_skew = float(max_sample_skew)
        self.start_tolerance = float(start_tolerance)
        self.max_joint_step = float(max_joint_step)
        self.max_joint_offset = max_joint_offset
        self.max_joint_velocity = float(max_joint_velocity)
        self.max_joint_acceleration = float(max_joint_acceleration)
        self.debug_angles = debug_angles
        self.recorder = recorder
        self.max_acc = [self.max_joint_acceleration] * 7
        self.rdk = rdk
        try:
            self._ensure_running()
            if self.rdk is None:
                self.rdk = load_flexiv_rdk()
            for side, sn in zip(SIDES, (left_robot_sn, right_robot_sn)):
                self._ensure_running()
                self.robots[side] = self.rdk.Robot(sn)
                self._ensure_running()
            # Do every read-only robot check before opening/unlocking either UArm.
            for side, robot in self.robots.items():
                self._ensure_running()
                if robot.fault():
                    raise RuntimeError(f"{side} robot reports a fault; no recovery was attempted")
                if not robot.operational():
                    raise RuntimeError(f"{side} robot is not operational; no enable was attempted")
                if robot.mode() != self.rdk.Mode.IDLE:
                    raise RuntimeError(f"{side} robot must be in IDLE mode before teleoperation")
                info = robot.info()
                if info.DoF != 7:
                    raise ValueError(f"{side} robot must report exactly seven DoF")
                q_min = np.asarray(info.q_min, dtype=np.float64)
                q_max = np.asarray(info.q_max, dtype=np.float64)
                qd_max = np.asarray(info.dq_max, dtype=np.float64)
                if (q_min.shape != (7,) or q_max.shape != (7,) or qd_max.shape != (7,)
                        or not np.isfinite(q_min).all() or not np.isfinite(q_max).all()
                        or not np.isfinite(qd_max).all() or np.any(q_min >= q_max)
                        or np.any(qd_max <= 0)):
                    raise ValueError(f"{side} robot returned invalid joint limits")
                limits = {
                    "q_min": np.maximum(q_min, RIZON4_Q_MIN),
                    "q_max": np.minimum(q_max, RIZON4_Q_MAX),
                    "dq_max": np.minimum(qd_max, RIZON4_QD_MAX),
                }
                if np.any(limits["q_min"] >= limits["q_max"]):
                    raise ValueError(f"{side} RDK and Rizon4 joint limits do not overlap")
                self.joint_limits[side] = limits
                self.max_vel[side] = np.minimum(
                    np.full(7, self.max_joint_velocity), limits["dq_max"]
                ).tolist()
                q = np.asarray(robot.states().q, dtype=np.float64)
                if q.shape != (7,) or not np.isfinite(q).all():
                    raise ValueError(f"{side} robot must report seven finite joint positions")
                if np.any(q < limits["q_min"]) or np.any(q > limits["q_max"]):
                    raise ValueError(f"{side} robot state is outside the Rizon4 hard limits")
            for side, port in zip(SIDES, (left_port, right_port)):
                self._ensure_running()
                self.leaders[side] = SerialLeader(
                    side, port, self.leader_rate, self.stop_event, self.errors,
                    debug_angles, serial_timeout=self.serial_timeout,
                )
                self._ensure_running()
                print(f"[INFO] {side}: UArm {Path(port).resolve()}")
        except BaseException:
            self.close()
            raise

    def start_serial_threads(self):
        for leader in self.leaders.values():
            self._ensure_running()
            leader.thread.start()

    def calibrate_leaders(self):
        for leader in self.leaders.values():
            leader.request_calibration()

    def _read_terminal_lines(self, timeout):
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            return []
        try:
            fd = sys.stdin.fileno()
        except (AttributeError, OSError, ValueError):
            # In-memory streams used by callers/tests have no blocking OS read.
            data = sys.stdin.readline()
        else:
            # Unlike readline(), this cannot wait for a missing newline on a pipe.
            data = os.read(fd, 4096).decode("utf-8", errors="replace")
        if not data:
            self._stdin_eof = True
            return []
        self._stdin_buffer += data
        lines = self._stdin_buffer.split("\n")
        self._stdin_buffer = lines.pop()
        return lines

    def _poll_exit(self):
        lines = self._read_terminal_lines(0.0)
        for line in lines:
            command = line.strip().lower()
            if command in {"q", "quit"}:
                if self.recorder is not None:
                    self.recorder.stop_episode(save=True)
                self.stop_event.set()
            elif self.recorder is not None and command:
                self.recorder.handle_command(command)
        if self._stdin_eof:
            self.stop_event.set()
        if self.recorder is not None:
            self.recorder.raise_if_failed()
        return self.stop_event.is_set()

    def wait_for_key(self, prompt):
        print(prompt, flush=True)
        while not self.stop_event.is_set():
            self._raise_worker_error()
            self._check_robot_states()
            lines = self._read_terminal_lines(0.1)
            if self._stdin_eof or any(
                    line.strip().lower() in {"q", "quit"} for line in lines):
                self.stop_event.set()
                break
            if any(not line.strip() for line in lines):
                self._ensure_running()
                return True
        self._raise_worker_error()
        return False

    def _raise_worker_error(self):
        try:
            side, exc = self.errors.get_nowait()
        except Empty:
            return
        raise RuntimeError(f"{side} UArm serial acquisition failed: {exc}") from exc

    def _ensure_running(self):
        self._raise_worker_error()
        if self.stop_event.is_set():
            raise _StopRequested("Teleoperation stop requested")

    def _warn_limited(self, key, message, interval=1.0):
        now = time.monotonic()
        if now - self._warnings.get(key, float("-inf")) >= interval:
            self._warnings[key] = now
            print(f"[WARN] {message}", file=sys.stderr)

    def _call_sdk(self, label, method, *args):
        self._poll_exit()
        self._ensure_running()
        started = time.monotonic()
        try:
            result = method(*args)
        finally:
            elapsed = time.monotonic() - started
            if elapsed > 1.0 / self.rate:
                self._warn_limited(
                    label, f"{label} took {elapsed:.3f}s; SDK calls are synchronous "
                    "and this loop is not hard real-time",
                )
        # Signals may set the shared event while a blocking SDK call is running.
        self._poll_exit()
        self._ensure_running()
        return result

    def _check_robot_states(self, expected_mode=None):
        for side, robot in self.robots.items():
            self._ensure_running()
            mode = expected_mode
            if mode is None:
                mode = (self.rdk.Mode.NRT_JOINT_POSITION if side in self.control_modes
                        else self.rdk.Mode.IDLE)
            if robot.fault() or not robot.operational() or robot.mode() != mode:
                raise RuntimeError(f"{side} robot fault, operational state or mode lost")
            self._ensure_running()

    def _wait_for_calibration(self):
        deadline = time.monotonic() + self.first_sample_timeout
        while not self.stop_event.is_set():
            self._poll_exit()
            self._ensure_running()
            self._check_robot_states(self.rdk.Mode.IDLE)
            if all(item.calibration_ready.is_set() for item in self.leaders.values()):
                # Commit both references together only after both serial reads succeeded.
                for leader in self.leaders.values():
                    leader.commit_calibration()
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for both UArm calibration frames")
            self.stop_event.wait(min(0.01, max(0.0, deadline - time.monotonic())))
        self._ensure_running()

    def _validate_sample(self, side, sample, previous=None, now=None):
        if not isinstance(sample, LeaderSample):
            raise ValueError(f"{side} acquisition did not return a LeaderSample")
        offsets = np.asarray(sample.offsets, dtype=np.float64)
        if offsets.shape != (NUM_SERVOS,) or not np.isfinite(offsets).all():
            raise ValueError(f"{side} sample must contain eight finite offsets")
        if (not isinstance(sample.sequence, (int, np.integer))
                or isinstance(sample.sequence, (bool, np.bool_)) or sample.sequence <= 0
                or not np.isfinite(sample.captured_at)):
            raise ValueError(f"{side} sample has invalid sequence or capture time")
        now = time.monotonic() if now is None else now
        age = now - sample.captured_at
        if age < 0:
            raise ValueError(f"{side} sample capture time is in the future")
        if age > self.sample_timeout:
            raise TimeoutError(
                f"{side} leader sample expired: age={age:.3f}s, "
                f"limit={self.sample_timeout:g}s; restart and recalibrate"
            )
        if previous is not None:
            if (sample.sequence < previous.sequence
                    or sample.captured_at < previous.captured_at):
                raise ValueError(f"{side} leader sample sequence/time moved backwards")
            if sample.sequence == previous.sequence:
                if (sample.captured_at != previous.captured_at
                        or not np.array_equal(offsets, previous.offsets)):
                    raise ValueError(f"{side} leader changed an existing sample")
            elif np.max(np.abs(offsets[:7] - previous.offsets[:7])) > self.max_joint_step:
                raise ValueError(
                    f"{side} leader joint offset jumped by more than "
                    f"{self.max_joint_step:g} rad between accepted frames"
                )

    def _validate_samples(self, samples, previous=None):
        now = time.monotonic()
        for side in SIDES:
            if samples.get(side) is None:
                raise RuntimeError(f"Missing {side} leader sample")
            self._validate_sample(side, samples[side],
                                  None if previous is None else previous.get(side), now)
        skew = abs(samples["left"].captured_at - samples["right"].captured_at)
        if skew > self.max_sample_skew:
            raise TimeoutError(
                f"Leader sample time skew {skew:.3f}s exceeds "
                f"{self.max_sample_skew:g}s; restart and recalibrate"
            )

    def _validate_start_position(self, samples):
        for side, sample in samples.items():
            if np.any(np.abs(sample.offsets[:7]) > self.start_tolerance):
                raise RuntimeError(
                    f"{side} UArm moved away from calibration zero by more than "
                    f"{self.start_tolerance:g} rad; restart and recalibrate"
                )
            if sample.offsets[7] < TRIGGER_RELEASE_ANGLE:
                raise RuntimeError(f"{side} trigger must be released before starting")

    def _refresh_samples(self, latest):
        for side, leader in self.leaders.items():
            sample = leader.latest()
            if sample is not None:
                latest[side] = sample

    def _accept_refreshed_samples(self, latest, previous):
        self._refresh_samples(latest)
        self._validate_samples(latest, previous)
        for side in SIDES:
            sample = latest[side]
            if self.mappings and sample.sequence > self._trigger_sequences.get(side, 0):
                if self.mappings[side].update_trigger(sample.offsets[7]):
                    if self.grippers_enabled:
                        self._pending_gripper_targets[side].append(
                            self.mappings[side].closed
                        )
                self._trigger_sequences[side] = sample.sequence
        return latest.copy()

    def _wait_for_start_samples(self):
        started = time.monotonic()
        confirmed_at = (started if self._start_confirmed_at is None
                        else self._start_confirmed_at)
        deadline = started + self.first_sample_timeout
        latest = {}
        while not self.stop_event.is_set():
            self._poll_exit()
            self._ensure_running()
            # Robot health is checked even when neither leader has a first frame.
            self._check_robot_states(self.rdk.Mode.IDLE)
            for side, leader in self.leaders.items():
                sample = leader.latest()
                if sample is None:
                    continue
                if not isinstance(sample, LeaderSample):
                    raise ValueError(f"{side} acquisition did not return a LeaderSample")
                if sample.captured_at < confirmed_at:
                    continue
                self._validate_sample(side, sample, latest.get(side))
                latest[side] = sample
            if all(side in latest for side in SIDES):
                self._validate_samples(latest)
                self._validate_start_position(latest)
                return latest
            if time.monotonic() >= deadline:
                missing = ", ".join(side for side in SIDES if side not in latest)
                raise TimeoutError(f"Timed out waiting for fresh start samples: {missing}")
            self.stop_event.wait(min(0.005, max(0.0, deadline - time.monotonic())))
        self._ensure_running()

    def _arm_after_confirmation(self):
        self._ensure_running()
        self._check_robot_states(self.rdk.Mode.IDLE)
        # Finish potentially slow gripper/tool setup in IDLE before final confirmation.
        if self.grippers_enabled:
            for side, robot in self.robots.items():
                self._ensure_running()
                self.grippers[side] = self.rdk.Gripper(robot)
                self._ensure_running()
                self.tools[side] = self.rdk.Tool(robot)
                name = self.gripper_names[side]
                params = self._call_sdk(f"{side} Gripper.params", self.grippers[side].params)
                enabled_name = params.name
                if not isinstance(enabled_name, str):
                    raise ValueError(f"{side} gripper returned an invalid device name")
                if enabled_name and enabled_name != name:
                    raise RuntimeError(
                        f"{side} gripper {enabled_name!r} is already enabled; requested "
                        f"{name!r}. Select the device manually; no Disable was attempted"
                    )
                if not enabled_name:
                    self._call_sdk(f"{side} Gripper.Enable",
                                   self.grippers[side].Enable, name)
                    params = self._call_sdk(
                        f"{side} Gripper.params", self.grippers[side].params
                    )
                    if params.name != name:
                        raise RuntimeError(f"{side} enabled gripper name does not match {name!r}")
                self._check_robot_states(self.rdk.Mode.IDLE)
                self._call_sdk(f"{side} Tool.Switch", self.tools[side].Switch,
                               self.tool_names[side])
                values = {attr: float(getattr(params, attr)) for attr in
                          ("min_width", "max_width", "min_vel", "max_vel",
                           "min_force", "max_force")}
                if (not all(np.isfinite(value) for value in values.values())
                        or values["min_width"] >= values["max_width"]
                        or values["min_vel"] <= 0
                        or values["min_vel"] > values["max_vel"]
                        or values["min_force"] > values["max_force"]):
                    raise ValueError(f"{side} gripper returned invalid parameters")
                self.gripper_params[side] = values
                print(f"[INFO] {side}: gripper={name!r}, tool={self.tool_names[side]!r}")
                if self.init_grippers:
                    self._ensure_running()
                    self.commanded_grippers.add(side)
                    self._call_sdk(f"{side} Gripper.Init", self.grippers[side].Init)
                    if not self.wait_for_key(
                            f"{side} GN01 initialization was requested. Wait for it to finish, "
                            "then press Enter; q aborts."):
                        raise _StopRequested("Aborted during gripper initialization")
        if not self.wait_for_key(
                "Setup is complete. Keep both UArms at their calibrated zero and release "
                "both triggers. Verify the workspace, then press Enter to capture fresh "
                "leader samples and robot baselines and start; q aborts."):
            raise _StopRequested("Aborted before final start confirmation")
        self._start_confirmed_at = time.monotonic()
        latest = dict(self._wait_for_start_samples())
        self._validate_samples(latest)
        self._validate_start_position(latest)
        for side, robot in self.robots.items():
            self._check_robot_states(self.rdk.Mode.IDLE)
            baseline = np.asarray(
                self._call_sdk(f"{side} Robot.states", robot.states).q, dtype=np.float64
            )
            if baseline.shape != (7,) or not np.isfinite(baseline).all():
                raise ValueError(f"{side} robot returned invalid baseline joint positions")
            limits = self.joint_limits[side]
            self.mappings[side] = ArmMapping(
                baseline, max_offset=self.max_joint_offset,
                q_min=limits["q_min"], q_max=limits["q_max"],
                joint_signs=JOINT_SIGNS,
            )
        previous = latest.copy()
        self._trigger_sequences = {side: latest[side].sequence for side in SIDES}
        self._pending_gripper_targets = {side: [] for side in SIDES}
        for side, robot in self.robots.items():
            self._poll_exit()
            self._ensure_running()
            previous = self._accept_refreshed_samples(latest, previous)
            self._validate_start_position(latest)
            self._check_robot_states()
            # Register before calling: SwitchMode may change mode and then fail.
            self.control_modes.add(side)
            self._call_sdk(f"{side} Robot.SwitchMode", robot.SwitchMode,
                           self.rdk.Mode.NRT_JOINT_POSITION)
            if robot.mode() != self.rdk.Mode.NRT_JOINT_POSITION:
                raise RuntimeError(f"{side} robot did not enter NRT joint-position mode")
            self._ensure_running()
            previous = latest.copy()
        self._refresh_samples(latest)
        self._validate_samples(latest, previous)
        self._validate_start_position(latest)
        self._start_samples = latest

    def _command_gripper(self, side, closed=None):
        self._ensure_running()
        gripper = self.grippers[side]
        params = self.gripper_params[side]
        closed = self.mappings[side].closed if closed is None else closed
        width = params["min_width"] if closed else params["max_width"]
        velocity = min(max(GRIPPER_VELOCITY, params["min_vel"]), params["max_vel"])
        force = min(max(GRIPPER_FORCE, params["min_force"]), params["max_force"])
        self.commanded_grippers.add(side)
        self._call_sdk(f"{side} Gripper.Move", gripper.Move, width, velocity, force)

    def _assert_control_ready(self, latest, previous, *, refresh=True):
        self._poll_exit()
        self._ensure_running()
        if refresh:
            previous = self._accept_refreshed_samples(latest, previous)
        else:
            self._validate_samples(latest, previous)
        self._check_robot_states(self.rdk.Mode.NRT_JOINT_POSITION)
        if refresh:
            return self._accept_refreshed_samples(latest, previous)
        self._validate_samples(latest, previous)
        return previous

    def _warn_mapping_limits(self, side, offsets, target):
        mapping = self.mappings[side]
        raw = offsets[:7] * mapping.joint_signs
        if (np.any(np.abs(raw) > mapping.max_offset)
                or not np.allclose(mapping.initial + raw, target, rtol=0, atol=1e-12)):
            self._warn_limited(
                f"{side}-limits",
                f"{side} joint target clipped by offset/absolute joint limits",
            )

    def _validate_first_target(self, side, target):
        current = np.asarray(
            self._call_sdk(f"{side} Robot.states", self.robots[side].states).q,
            dtype=np.float64,
        )
        if current.shape != (7,) or not np.isfinite(current).all():
            raise ValueError(f"{side} robot returned invalid current joint positions")
        if np.any(np.abs(target - current) > self.start_tolerance):
            raise RuntimeError(
                f"{side} first target differs from the current robot position by more "
                f"than {self.start_tolerance:g} rad; restart and recalibrate"
            )

    def _wait_control_period(self, deadline, latest):
        previous = latest.copy()
        while time.monotonic() < deadline:
            self._poll_exit()
            self._ensure_running()
            self._check_robot_states(self.rdk.Mode.NRT_JOINT_POSITION)
            previous = self._accept_refreshed_samples(latest, previous)
            self.stop_event.wait(min(0.02, max(0.0, deadline - time.monotonic())))
        return previous

    def _record_control_sample(self, targets):
        if self.recorder is None or not self.recorder.should_sample():
            return
        states = []
        actions = []
        for side in SIDES:
            q = np.asarray(
                self._call_sdk(f"{side} Robot.states", self.robots[side].states).q,
                dtype=np.float64,
            )
            if q.shape != (7,) or not np.isfinite(q).all():
                raise ValueError(f"{side} robot returned invalid recording state")
            states.extend(q.tolist())
            actions.extend(np.asarray(targets[side], dtype=np.float64).tolist())
            if self.grippers_enabled:
                gripper_state = self._call_sdk(
                    f"{side} Gripper.states", self.grippers[side].states
                )
                width = float(gripper_state.width)
                if not np.isfinite(width):
                    raise ValueError(f"{side} gripper returned invalid recording width")
                params = self.gripper_params[side]
                states.append(width)
                actions.append(
                    params["min_width"] if self.mappings[side].closed
                    else params["max_width"]
                )
        self.recorder.add_frame(
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.float32),
        )

    def run_control(self):
        self._arm_after_confirmation()
        latest = self._start_samples.copy()
        previous = latest.copy()
        period = 1.0 / self.rate
        first_command = True
        report_at = time.monotonic()
        report_sequences = {side: latest[side].sequence for side in SIDES}
        ticks = overruns = 0
        print("[INFO] Teleoperation running. Type q then Enter to stop. "
              "Samples may be reused only while fresh; SDK stop completion has no deadline.")
        if self.recorder is not None:
            print("[RECORD] Enter s to start an episode, e to save, d to discard, "
                  "q to save the active episode and stop.")
        while not self.stop_event.is_set():
            tick = time.monotonic()
            self._poll_exit()
            self._ensure_running()
            self._check_robot_states(self.rdk.Mode.NRT_JOINT_POSITION)
            self._refresh_samples(latest)
            self._validate_samples(latest, previous)
            if first_command:
                self._validate_start_position(latest)
            targets = {}
            # Validate both targets before either arm receives a command.
            for side in SIDES:
                target = self.mappings[side].convert_joints(latest[side].offsets)
                if target.shape != (7,) or not np.isfinite(target).all():
                    raise ValueError(f"{side} computed an invalid joint target")
                if first_command and np.any(
                        np.abs(target - self.mappings[side].initial) > self.start_tolerance):
                    raise ValueError(f"{side} first target is too far from its live baseline")
                targets[side] = target
                self._warn_mapping_limits(side, latest[side].offsets, target)
                if latest[side].sequence > self._trigger_sequences.get(side, 0):
                    if self.mappings[side].update_trigger(latest[side].offsets[7]):
                        if self.grippers_enabled:
                            self._pending_gripper_targets[side].append(
                                self.mappings[side].closed
                            )
                    self._trigger_sequences[side] = latest[side].sequence
            if first_command:
                for side in SIDES:
                    self._validate_first_target(side, targets[side])
            previous = latest.copy()
            for side in SIDES:
                previous = self._assert_control_ready(latest, previous, refresh=False)
                if first_command:
                    self._validate_first_target(side, targets[side])
                    previous = self._assert_control_ready(latest, previous, refresh=False)
                self._call_sdk(
                    f"{side} Robot.SendJointPosition",
                    self.robots[side].SendJointPosition,
                    targets[side].tolist(), ZERO_VEL, self.max_vel[side], self.max_acc,
                )
            previous = self._assert_control_ready(latest, previous)
            # Keep all SDK calls in this thread; their thread safety is not assumed.
            for side in SIDES:
                while self._pending_gripper_targets[side] and self.grippers_enabled:
                    closed = self._pending_gripper_targets[side].pop(0)
                    self._command_gripper(side, closed=closed)
                    previous = self._assert_control_ready(latest, previous)
            self._record_control_sample(targets)
            first_command = False
            elapsed = time.monotonic() - tick
            ticks += 1
            if elapsed > period:
                overruns += 1
                self._warn_limited(
                    "overrun", f"Control work took {elapsed:.3f}s "
                    f"(budget {period:.3f}s); inspect SDK/serial latency",
                )
            now = time.monotonic()
            if now - report_at >= 5.0:
                interval = now - report_at
                details = ", ".join(
                    f"{side}: leader={(latest[side].sequence - report_sequences[side]) / interval:.1f}"
                    f"Hz age={now - latest[side].captured_at:.3f}s" for side in SIDES
                )
                print(f"[STATS] control={ticks / interval:.1f}Hz overruns={overruns}; {details}")
                report_sequences = {side: latest[side].sequence for side in SIDES}
                report_at, ticks, overruns = now, 0, 0
            previous = self._wait_control_period(tick + period, latest)
        self._raise_worker_error()

    def run(self):
        try:
            self.start_serial_threads()
            print(
                "Ensure both Rizon4 robots are operational and in IDLE mode."
            )
            print(
                "Release both E-stops and clear faults manually; this program "
                "will not enable or recover robots."
            )
            print("Position both UArms, release both triggers, then hold still.")
            if self.wait_for_key("Press Enter to calibrate both UArms; q aborts."):
                self.calibrate_leaders()
                self._wait_for_calibration()
                self.run_control()
        except _StopRequested:
            pass
        except KeyboardInterrupt:
            self.stop_event.set()
        finally:
            self.close()
        self._raise_worker_error()

    def close(self):
        self.stop_event.set()
        if self._closed:
            return
        self._closed = True
        # Stop is a synchronous native call with no Python deadline. Try each controlled
        # robot before gripper cleanup.
        for side, robot in self.robots.items():
            if side not in self.control_modes:
                continue
            try:
                started = time.monotonic()
                robot.Stop()
                elapsed = time.monotonic() - started
                if elapsed > 1.0 / self.rate:
                    print(f"[INFO] {side} Robot.Stop completed in {elapsed:.3f}s")
            except Exception as exc:
                print(f"[WARN] {side} best-effort Robot.Stop failed: {exc}", file=sys.stderr)
        for side, gripper in self.grippers.items():
            if side not in self.commanded_grippers:
                continue
            try:
                gripper.Stop()
            except Exception as exc:
                print(f"[WARN] {side} best-effort Gripper.Stop failed: {exc}", file=sys.stderr)
        for leader in self.leaders.values():
            try:
                leader.close()
            except Exception as exc:
                print(f"[WARN] UArm cleanup failed: {exc}", file=sys.stderr)
        self.leaders.clear()
        self.grippers.clear()
        self.tools.clear()
        self.gripper_params.clear()
        self.commanded_grippers.clear()
        self.control_modes.clear()
        self.robots.clear()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-robot-sn", required=True)
    parser.add_argument("--right-robot-sn", required=True)
    parser.add_argument("--left-port", default="/dev/ttyUSB0")
    parser.add_argument("--right-port", default="/dev/ttyUSB1")
    parser.add_argument("--left-gripper-name",
                        help="Exact left device name from Flexiv Elements > Settings > Device")
    parser.add_argument("--right-gripper-name",
                        help="Exact right device name from Flexiv Elements > Settings > Device")
    parser.add_argument("--left-tool-name",
                        help="Left configured tool name (defaults to the gripper device name)")
    parser.add_argument("--right-tool-name",
                        help="Right configured tool name (defaults to the gripper device name)")
    parser.add_argument("--rate", type=float, default=50.0,
                        help="Joint target dispatch frequency, in [0.1, 100] Hz")
    parser.add_argument("--leader-rate", type=float, default=50.0,
                        help="Requested full-frame acquisition frequency, in [0.1, 100] Hz")
    parser.add_argument("--serial-timeout", type=float, default=0.025,
                        help="Deadline for each individual servo query, in seconds")
    parser.add_argument("--sample-timeout", type=float, default=0.25,
                        help="Maximum sample age measured from its first joint read, in seconds")
    parser.add_argument("--first-sample-timeout", type=float, default=2.0,
                        help="Deadline for calibration/fresh startup frames, in seconds")
    parser.add_argument("--max-sample-skew", type=float, default=0.1,
                        help="Maximum left/right frame capture-time difference, in seconds")
    parser.add_argument("--start-tolerance", type=float, default=0.05,
                        help="Maximum startup displacement from calibrated leader zero, in rad")
    parser.add_argument("--max-joint-step", type=float, default=0.35,
                        help="Maximum joint offset change between accepted new frames, in rad")
    parser.add_argument("--max-joint-offset", type=float, default=MAX_JOINT_OFFSET)
    parser.add_argument("--max-joint-velocity", type=float,
                        default=DEFAULT_MAX_JOINT_VELOCITY,
                        help="Conservative NRT speed limit in rad/s, capped at Rizon4 limits")
    parser.add_argument("--max-joint-acceleration", type=float,
                        default=DEFAULT_MAX_JOINT_ACCELERATION,
                        help="NRT acceleration limit in rad/s^2")
    parser.add_argument("--no-grippers", action="store_true",
                        help="Disable default-on GN01 trigger control")
    parser.add_argument("--init-grippers", action="store_true",
                        help="Deliberately call Gripper.Init before final start confirmation")
    parser.add_argument("--debug-angles", action="store_true")
    parser.add_argument("--record-dataset", action="store_true",
                        help="Record episodes to a local LeRobot dataset")
    parser.add_argument("--resume", action="store_true",
                        help="Append new episodes to the existing local --dataset-root")
    parser.add_argument("--dataset-root", default="./datasets/flexiv_dual_rizon4",
                        help="Local dataset directory")
    parser.add_argument("--repo-id", default="local/flexiv_dual_rizon4",
                        help="LeRobot dataset identifier, e.g. local/flexiv_dual_rizon4")
    parser.add_argument("--task", default="Bimanual teleoperation",
                        help="Task label stored with every recorded frame")
    parser.add_argument("--camera-top-serial")
    parser.add_argument("--camera-left-wrist-serial")
    parser.add_argument("--camera-right-wrist-serial")
    parser.add_argument("--record-fps", type=int, default=30)
    parser.add_argument("--camera-fps", type=int, default=30)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--max-camera-age", type=float, default=0.12,
                        help="Maximum allowed camera frame age in seconds")
    parser.add_argument("--max-camera-skew", type=float, default=0.10,
                        help="Maximum capture-time skew across the three cameras")
    args = parser.parse_args(argv)
    for name in ("left_robot_sn", "right_robot_sn", "left_port", "right_port"):
        if not getattr(args, name).strip():
            parser.error(f"--{name.replace('_', '-')} must not be empty")
    if args.left_robot_sn.strip() == args.right_robot_sn.strip():
        parser.error("left and right robot serial numbers must differ")
    if not args.no_grippers and (not args.left_gripper_name or not args.right_gripper_name):
        parser.error(
            "--left-gripper-name and --right-gripper-name are required unless "
            "--no-grippers is set"
        )
    if args.init_grippers and args.no_grippers:
        parser.error("--init-grippers cannot be combined with --no-grippers")
    camera_serial_args = (args.camera_top_serial, args.camera_left_wrist_serial,
                          args.camera_right_wrist_serial)
    if args.resume and not args.record_dataset:
        parser.error("--resume requires --record-dataset")
    if args.record_dataset:
        if LeRobotRecorder is None:
            parser.error("LeRobot is unavailable; activate the configured lerobot environment")
        if any(not value or not value.strip() for value in camera_serial_args):
            parser.error("--record-dataset requires all three camera serial arguments")
        if len(set(camera_serial_args)) != 3:
            parser.error("The three camera serial numbers must be distinct")
        if not args.task.strip() or not args.repo_id.strip() or not args.dataset_root.strip():
            parser.error("--task, --repo-id and --dataset-root must not be empty")
        if not 1 <= args.record_fps <= args.camera_fps <= 60:
            parser.error("Require 1 <= --record-fps <= --camera-fps <= 60")
        if args.camera_width <= 0 or args.camera_height <= 0:
            parser.error("Camera width and height must be positive")
        if (not np.isfinite(args.max_camera_age) or args.max_camera_age <= 0
                or not np.isfinite(args.max_camera_skew) or args.max_camera_skew <= 0):
            parser.error("Camera age and skew limits must be finite and positive")
    for name in ("left_gripper_name", "right_gripper_name", "left_tool_name",
                 "right_tool_name"):
        value = getattr(args, name)
        if value is not None and not value.strip():
            parser.error(f"--{name.replace('_', '-')} must not be empty")
    try:
        _validate_options(**{
            name: getattr(args, name) for name in (
                "rate", "leader_rate", "serial_timeout", "sample_timeout",
                "first_sample_timeout", "max_sample_skew", "start_tolerance",
                "max_joint_step", "max_joint_offset", "max_joint_velocity",
                "max_joint_acceleration",
            )
        })
    except ValueError as exc:
        parser.error(str(exc))
    if 1.0 / args.leader_rate >= args.sample_timeout:
        parser.error("1 / --leader-rate must be less than --sample-timeout")
    return args


def main(argv=None):
    args = parse_args(argv)
    stop_event = Event()
    handlers = {}
    teleoperator = None
    recorder = None

    def request_stop(signum, frame):
        stop_event.set()

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, request_stop)
        if args.record_dataset:
            recorder = LeRobotRecorder(
                root=args.dataset_root,
                resume=args.resume,
                repo_id=args.repo_id,
                task=args.task,
                camera_serials={
                    "top": args.camera_top_serial,
                    "wrist_left": args.camera_left_wrist_serial,
                    "wrist_right": args.camera_right_wrist_serial,
                },
                include_grippers=not args.no_grippers,
                record_fps=args.record_fps,
                camera_fps=args.camera_fps,
                width=args.camera_width,
                height=args.camera_height,
                max_camera_age=args.max_camera_age,
                max_camera_skew=args.max_camera_skew,
            )
            recorder.start()
        teleoperator = DualRealTeleoperator(
            left_robot_sn=args.left_robot_sn,
            right_robot_sn=args.right_robot_sn,
            left_port=args.left_port,
            right_port=args.right_port,
            left_gripper_name=args.left_gripper_name,
            right_gripper_name=args.right_gripper_name,
            left_tool_name=args.left_tool_name,
            right_tool_name=args.right_tool_name,
            rate=args.rate,
            leader_rate=args.leader_rate,
            serial_timeout=args.serial_timeout,
            sample_timeout=args.sample_timeout,
            first_sample_timeout=args.first_sample_timeout,
            max_sample_skew=args.max_sample_skew,
            start_tolerance=args.start_tolerance,
            max_joint_step=args.max_joint_step,
            max_joint_offset=args.max_joint_offset,
            max_joint_velocity=args.max_joint_velocity,
            max_joint_acceleration=args.max_joint_acceleration,
            grippers=not args.no_grippers,
            init_grippers=args.init_grippers,
            debug_angles=args.debug_angles,
            stop_event=stop_event,
            recorder=recorder,
        )
        teleoperator.run()
    except _StopRequested:
        pass
    except KeyboardInterrupt:
        stop_event.set()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        try:
            if teleoperator is not None:
                teleoperator.close()
        finally:
            try:
                if recorder is not None:
                    # An active episode is deliberately not committed on abnormal exit.
                    recorder.close()
            finally:
                for signum, previous in handlers.items():
                    signal.signal(signum, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
