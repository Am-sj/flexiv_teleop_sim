"""Control one operational Flexiv Rizon4 robot from one UArm leader.

This entrypoint targets flexivrdk 1.9.3 (robot software v3.11.2).
It never enables a robot or clears a fault.
"""

import argparse
from importlib.metadata import PackageNotFoundError, version as distribution_version
import os
from pathlib import Path
from queue import Empty, Queue
import select
import signal
import sys
from threading import Event
import time

import numpy as np

from dual_teleop_real import (
    ArmMapping,
    DEFAULT_MAX_JOINT_ACCELERATION,
    DEFAULT_MAX_JOINT_VELOCITY,
    GRIPPER_FORCE,
    GRIPPER_VELOCITY,
    MAX_JOINT_OFFSET,
    NUM_SERVOS,
    RIZON4_QD_MAX,
    RIZON4_Q_MAX,
    RIZON4_Q_MIN,
    TRIGGER_RELEASE_ANGLE,
    ZERO_VEL,
    LeaderSample,
    SerialLeader,
    _StopRequested,
    _validate_options,
)

REQUIRED_RDK_VERSION = "1.9.3"


class SingleSerialLeader(SerialLeader):
    """Add port and command context to single-arm serial errors."""

    def send_command(self, command):
        try:
            return super().send_command(command)
        except Exception as exc:
            raise RuntimeError(
                f"{self.port} command {command!r} failed "
                f"({type(exc).__name__}): {exc}"
            ) from exc


def load_flexiv_rdk():
    """Load only the RDK release compatible with robot software v3.11.2."""
    try:
        installed_version = distribution_version("flexivrdk")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            f"Install flexivrdk=={REQUIRED_RDK_VERSION} in this Python environment"
        ) from exc
    if installed_version != REQUIRED_RDK_VERSION:
        raise RuntimeError(
            f"This entrypoint requires flexivrdk=={REQUIRED_RDK_VERSION} "
            f"for robot software v3.11.2; found {installed_version}"
        )
    import flexivrdk
    return flexivrdk


def _require_linux():
    if sys.platform != "linux":
        raise RuntimeError("single_teleop_real.py requires Linux; Windows is not supported")


class SingleRealTeleoperator:
    """Coordinate one existing/operational Rizon4 robot and one UArm leader."""

    def __init__(self, robot_sn, port, gripper_name=None, tool_name=None,
                 rate=50.0, leader_rate=50.0, serial_timeout=0.025,
                 sample_timeout=0.25, first_sample_timeout=2.0,
                 start_tolerance=0.05, max_joint_step=0.35,
                 max_joint_offset=MAX_JOINT_OFFSET,
                 max_joint_velocity=DEFAULT_MAX_JOINT_VELOCITY,
                 max_joint_acceleration=DEFAULT_MAX_JOINT_ACCELERATION,
                 grippers=True, init_grippers=False, debug_angles=False,
                 rdk=None, stop_event=None):
        _require_linux()
        for label, value in (("robot_sn", robot_sn), ("port", port)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label.replace('_', '-')} must not be empty")
        if grippers and (not gripper_name or not gripper_name.strip()):
            raise ValueError("A full Flexiv Elements device name is required for gripper control")
        if init_grippers and not grippers:
            raise ValueError("--init-grippers cannot be combined with --no-grippers")
        if tool_name is not None and not tool_name.strip():
            raise ValueError("Tool name must not be empty")
        _validate_options(
            rate=rate, leader_rate=leader_rate, serial_timeout=serial_timeout,
            sample_timeout=sample_timeout, first_sample_timeout=first_sample_timeout,
            start_tolerance=start_tolerance, max_joint_step=max_joint_step,
            max_joint_offset=max_joint_offset, max_joint_velocity=max_joint_velocity,
            max_joint_acceleration=max_joint_acceleration,
        )
        if 1.0 / leader_rate >= sample_timeout:
            raise ValueError("1 / --leader-rate must be less than --sample-timeout")

        self.stop_event = Event() if stop_event is None else stop_event
        self._closed = False
        self._stdin_buffer = ""
        self._stdin_eof = False
        self._start_confirmed_at = None
        self._control_mode_entered = False
        self._gripper_commanded = False
        self._gripper_target_width = None
        self._gripper_feedback_deadline = 0.0
        self._gripper_feedback_next = 0.0
        self._gripper_motion_reported = False
        self.robot = None
        self.leader = None
        self.gripper = None
        self.tool = None
        self.gripper_params = None
        self.errors = Queue()
        self.rdk = rdk
        self.robot_sn = robot_sn
        self.port = port
        self.gripper_name = gripper_name
        self.tool_name = tool_name or gripper_name
        self.rate = float(rate)
        self.leader_rate = float(leader_rate)
        self.serial_timeout = float(serial_timeout)
        self.sample_timeout = float(sample_timeout)
        self.first_sample_timeout = float(first_sample_timeout)
        self.start_tolerance = float(start_tolerance)
        self.max_joint_step = float(max_joint_step)
        self.max_joint_offset = float(max_joint_offset)
        self.max_joint_velocity = float(max_joint_velocity)
        self.max_joint_acceleration = float(max_joint_acceleration)
        self.max_acc = [self.max_joint_acceleration] * 7
        self.debug_angles = debug_angles
        self.grippers_enabled = grippers
        self.init_grippers = init_grippers
        self.mapping = None
        self.joint_limits = None
        self.max_vel = None
        self.latest_sample = None
        self.previous_sample = None

        try:
            if self.rdk is None:
                self.rdk = load_flexiv_rdk()
            self._ensure_running()
            self.robot = self.rdk.Robot(robot_sn)
            self._ensure_running()
            if self.robot.fault():
                raise RuntimeError("Robot reports a fault; no recovery was attempted")
            if not self.robot.operational():
                raise RuntimeError("Robot is not operational; no enable was attempted")
            if self.robot.mode() != self.rdk.Mode.IDLE:
                raise RuntimeError("Robot must be in IDLE mode before teleoperation")
            info = self.robot.info()
            if info.DoF != 7:
                raise ValueError("Robot must report exactly seven DoF")
            q_min = np.asarray(info.q_min, dtype=np.float64)
            q_max = np.asarray(info.q_max, dtype=np.float64)
            qd_max = np.asarray(info.dq_max, dtype=np.float64)
            if (q_min.shape != (7,) or q_max.shape != (7,) or qd_max.shape != (7,)
                    or not np.isfinite(q_min).all() or not np.isfinite(q_max).all()
                    or not np.isfinite(qd_max).all() or np.any(q_min >= q_max)
                    or np.any(qd_max <= 0)):
                raise ValueError("Robot returned invalid joint limits")
            self.joint_limits = {
                "q_min": np.maximum(q_min, RIZON4_Q_MIN),
                "q_max": np.minimum(q_max, RIZON4_Q_MAX),
                "dq_max": np.minimum(qd_max, RIZON4_QD_MAX),
            }
            if np.any(self.joint_limits["q_min"] >= self.joint_limits["q_max"]):
                raise ValueError("RDK and Rizon4 joint limits do not overlap")
            self.max_vel = np.minimum(
                np.full(7, self.max_joint_velocity), self.joint_limits["dq_max"]
            ).tolist()
            q = np.asarray(self.robot.states().q, dtype=np.float64)
            if q.shape != (7,) or not np.isfinite(q).all():
                raise ValueError("Robot must report seven finite joint positions")
            if np.any(q < self.joint_limits["q_min"]) or np.any(q > self.joint_limits["q_max"]):
                raise ValueError("Robot state is outside the Rizon4 hard limits")

            self._ensure_running()
            self.leader = SingleSerialLeader(
                "single", port, self.leader_rate, self.stop_event, self.errors,
                debug_angles, serial_timeout=self.serial_timeout,
            )
            print(f"[INFO] UArm: {Path(port).resolve()}")
        except BaseException:
            self.close()
            raise

    def _read_terminal_lines(self, timeout):
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
        if not ready:
            return []
        try:
            fd = sys.stdin.fileno()
        except (AttributeError, OSError, ValueError):
            data = sys.stdin.readline()
        else:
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
        if self._stdin_eof or any(line.strip().lower() in {"q", "quit"} for line in lines):
            self.stop_event.set()
        return self.stop_event.is_set()

    def _raise_worker_error(self):
        if self.errors is None:
            return
        try:
            _, exc = self.errors.get_nowait()
        except Empty:
            return
        raise RuntimeError(f"UArm serial acquisition failed: {exc}") from exc

    def _ensure_running(self):
        self._raise_worker_error()
        if self.stop_event.is_set():
            raise _StopRequested("Teleoperation stop requested")

    def _check_robot_state(self, expected_mode=None):
        self._ensure_running()
        mode = expected_mode
        if mode is None:
            mode = (self.rdk.Mode.NRT_JOINT_POSITION if self._control_mode_entered
                    else self.rdk.Mode.IDLE)
        if self.robot.fault() or not self.robot.operational() or self.robot.mode() != mode:
            raise RuntimeError("Robot fault, operational state or mode lost")
        self._ensure_running()

    def _call_sdk(self, label, method, *args):
        self._poll_exit()
        self._ensure_running()
        started = time.monotonic()
        try:
            result = method(*args)
        finally:
            elapsed = time.monotonic() - started
            if elapsed > 1.0 / self.rate:
                print(f"[WARN] {label} took {elapsed:.3f}s; SDK calls are synchronous")
        self._poll_exit()
        self._ensure_running()
        return result

    def _wait_for_key(self, prompt):
        print(prompt, flush=True)
        while not self.stop_event.is_set():
            self._raise_worker_error()
            self._check_robot_state()
            lines = self._read_terminal_lines(0.1)
            if self._stdin_eof or any(line.strip().lower() in {"q", "quit"} for line in lines):
                self.stop_event.set()
                break
            if any(not line.strip() for line in lines):
                self._ensure_running()
                return True
        self._raise_worker_error()
        return False

    def _wait_for_calibration(self):
        deadline = time.monotonic() + self.first_sample_timeout
        while not self.stop_event.is_set():
            self._poll_exit()
            self._check_robot_state(self.rdk.Mode.IDLE)
            if self.leader.calibration_ready.is_set():
                self.leader.commit_calibration()
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for UArm calibration frame")
            self.stop_event.wait(min(0.01, max(0.0, deadline - time.monotonic())))
        self._ensure_running()

    def _validate_sample(self, sample, previous=None):
        if not isinstance(sample, LeaderSample):
            raise ValueError("UArm acquisition did not return a valid sample")
        offsets = np.asarray(sample.offsets, dtype=np.float64)
        if offsets.shape != (NUM_SERVOS,) or not np.isfinite(offsets).all():
            raise ValueError("UArm sample must contain eight finite offsets")
        if sample.sequence <= 0 or not np.isfinite(sample.captured_at):
            raise ValueError("UArm sample has invalid sequence or capture time")
        age = time.monotonic() - sample.captured_at
        if age < 0 or age > self.sample_timeout:
            raise TimeoutError(f"UArm sample expired or has a future timestamp (age={age:.3f}s)")
        if previous is not None:
            if sample.sequence < previous.sequence or sample.captured_at < previous.captured_at:
                raise ValueError("UArm sample sequence or time moved backwards")
            if sample.sequence == previous.sequence:
                if sample.captured_at != previous.captured_at or not np.array_equal(
                        offsets, previous.offsets):
                    raise ValueError("UArm changed an existing sample")
            elif np.max(np.abs(offsets[:7] - previous.offsets[:7])) > self.max_joint_step:
                raise ValueError(
                    f"UArm joint offset jumped by more than {self.max_joint_step:g} rad"
                )

    def _wait_for_start_sample(self):
        deadline = time.monotonic() + self.first_sample_timeout
        while not self.stop_event.is_set():
            self._poll_exit()
            self._check_robot_state(self.rdk.Mode.IDLE)
            sample = self.leader.latest()
            if sample is not None and sample.captured_at >= self._start_confirmed_at:
                self._validate_sample(sample)
                if np.any(np.abs(sample.offsets[:7]) > self.start_tolerance):
                    raise RuntimeError("UArm moved away from calibration zero; restart and recalibrate")
                if sample.offsets[7] < TRIGGER_RELEASE_ANGLE:
                    raise RuntimeError("UArm trigger must be released before starting")
                return sample
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for a fresh UArm startup frame")
            self.stop_event.wait(min(0.005, max(0.0, deadline - time.monotonic())))
        self._ensure_running()

    def _setup_gripper(self):
        if not self.grippers_enabled:
            return
        self.gripper = self.rdk.Gripper(self.robot)
        self.tool = self.rdk.Tool(self.robot)
        params = self._call_sdk("Gripper.params", self.gripper.params)
        if not isinstance(params.name, str):
            raise ValueError("Gripper returned an invalid device name")
        if params.name and params.name != self.gripper_name:
            raise RuntimeError(
                f"Gripper {params.name!r} is enabled; requested {self.gripper_name!r}"
            )
        if not params.name:
            self._call_sdk("Gripper.Enable", self.gripper.Enable, self.gripper_name)
            params = self._call_sdk("Gripper.params", self.gripper.params)
            if params.name != self.gripper_name:
                raise RuntimeError("Enabled gripper name does not match the requested device")
        self._check_robot_state(self.rdk.Mode.IDLE)
        self._call_sdk("Tool.Switch", self.tool.Switch, self.tool_name)
        values = {attr: float(getattr(params, attr)) for attr in
                  ("min_width", "max_width", "min_vel", "max_vel", "min_force", "max_force")}
        if (not all(np.isfinite(value) for value in values.values())
                or values["min_width"] >= values["max_width"]
                or values["min_vel"] <= 0 or values["min_vel"] > values["max_vel"]
                or values["min_force"] > values["max_force"]):
            raise ValueError(f"Gripper returned invalid parameters: {values}")
        self.gripper_params = values
        print(f"[INFO] gripper={self.gripper_name!r}, tool={self.tool_name!r}")
        if self.init_grippers:
            self._call_sdk("Gripper.Init", self.gripper.Init)
            if not self._wait_for_key(
                    "GN01 initialization was requested. Wait for it to finish, then press "
                    "Enter; q aborts."):
                raise _StopRequested("Aborted during gripper initialization")

    def _arm_after_confirmation(self):
        self._check_robot_state(self.rdk.Mode.IDLE)
        if not self._wait_for_key(
                "Calibration is complete. Keep the UArm still at its calibrated pose, "
                "release the trigger, verify the workspace, then press Enter to start; "
                "q aborts."):
            raise _StopRequested("Aborted before final start confirmation")
        self._start_confirmed_at = time.monotonic()
        sample = self._wait_for_start_sample()
        baseline = np.asarray(self._call_sdk("Robot.states", self.robot.states).q, dtype=np.float64)
        if baseline.shape != (7,) or not np.isfinite(baseline).all():
            raise ValueError("Robot returned invalid baseline joint positions")
        self.mapping = ArmMapping(
            baseline, max_offset=self.max_joint_offset,
            q_min=self.joint_limits["q_min"], q_max=self.joint_limits["q_max"],
        )
        if self.grippers_enabled:
            gripper_state = self._call_sdk("Gripper.states", self.gripper.states)
            if not np.isfinite(gripper_state.width):
                raise ValueError("Gripper returned an invalid initial width")
            midpoint = (self.gripper_params["min_width"]
                        + self.gripper_params["max_width"]) / 2.0
            self.mapping.closed = gripper_state.width <= midpoint
            if self.debug_angles:
                state = "closed" if self.mapping.closed else "open"
                print(
                    f"[GRIPPER] initial state: {state}, "
                    f"width={gripper_state.width:.4f} m"
                )
        self.latest_sample = sample
        self.previous_sample = sample
        self._check_robot_state(self.rdk.Mode.IDLE)
        self._control_mode_entered = True
        self._call_sdk("Robot.SwitchMode", self.robot.SwitchMode,
                       self.rdk.Mode.NRT_JOINT_POSITION)
        if self.robot.mode() != self.rdk.Mode.NRT_JOINT_POSITION:
            raise RuntimeError("Robot did not enter NRT joint-position mode")

    def _command_gripper(self, closed):
        params = self.gripper_params
        width = params["min_width"] if closed else params["max_width"]
        velocity = min(max(GRIPPER_VELOCITY, params["min_vel"]), params["max_vel"])
        force = min(max(GRIPPER_FORCE, params["min_force"]), params["max_force"])
        self._gripper_commanded = True
        self._call_sdk("Gripper.Move", self.gripper.Move, width, velocity, force)
        if self.debug_angles:
            action = "close" if closed else "open"
            print(
                f"[GRIPPER] {action} command accepted: target_width={width:.4f} m, "
                f"velocity={velocity:.4f} m/s, force_limit={force:.1f} N"
            )
        self._gripper_target_width = width
        self._gripper_feedback_deadline = time.monotonic() + 3.0
        self._gripper_feedback_next = time.monotonic() + 0.1
        self._gripper_motion_reported = False

    def _poll_gripper_feedback(self, now):
        if (not self.debug_angles or self._gripper_target_width is None
                or now < self._gripper_feedback_next):
            return
        state = self._call_sdk("Gripper.states", self.gripper.states)
        self._gripper_feedback_next = now + 0.1
        target = self._gripper_target_width
        if state.is_moving:
            if not self._gripper_motion_reported:
                print(
                    f"[GRIPPER] moving: width={state.width:.4f} m, "
                    f"force={state.force:.1f} N"
                )
                self._gripper_motion_reported = True
            if now < self._gripper_feedback_deadline:
                return
        if abs(state.width - target) <= 0.002:
            print(
                f"[GRIPPER] target reached: width={state.width:.4f} m, "
                f"force={state.force:.1f} N"
            )
            self._gripper_target_width = None
            return
        if now >= self._gripper_feedback_deadline:
            print(
                f"[WARN] Gripper did not reach target_width={target:.4f} m within 3 s; "
                f"feedback_width={state.width:.4f} m, force={state.force:.1f} N, "
                f"is_moving={state.is_moving}",
                file=sys.stderr,
            )
            self._gripper_target_width = None

    def run_control(self):
        self._arm_after_confirmation()
        period = 1.0 / self.rate
        mapping = self.mapping
        previous = self.previous_sample
        trigger_sequence = self.latest_sample.sequence
        first_command = True
        print("[INFO] Teleoperation running. Type q then Enter to stop.")
        while not self.stop_event.is_set():
            tick = time.monotonic()
            self._poll_exit()
            self._check_robot_state(self.rdk.Mode.NRT_JOINT_POSITION)
            sample = self.leader.latest()
            if sample is not None:
                self._validate_sample(sample, previous)
                self.latest_sample = sample
                previous = sample
            self._validate_sample(self.latest_sample, previous if sample is None else None)
            target = mapping.convert_joints(self.latest_sample.offsets)
            if first_command:
                if np.any(np.abs(self.latest_sample.offsets[:7]) > self.start_tolerance):
                    raise RuntimeError("UArm moved before the first command; restart and recalibrate")
                current = np.asarray(self._call_sdk("Robot.states", self.robot.states).q,
                                     dtype=np.float64)
                if current.shape != (7,) or not np.isfinite(current).all():
                    raise ValueError("Robot returned invalid current joint positions")
                if np.any(np.abs(target - current) > self.start_tolerance):
                    raise RuntimeError("First target differs from robot position; restart and recalibrate")
            self._check_robot_state(self.rdk.Mode.NRT_JOINT_POSITION)
            self._call_sdk("Robot.SendJointPosition", self.robot.SendJointPosition,
                           target.tolist(), ZERO_VEL, self.max_vel, self.max_acc)
            self._poll_gripper_feedback(tick)
            if self.latest_sample.sequence > trigger_sequence:
                if mapping.update_trigger(self.latest_sample.offsets[7]) and self.grippers_enabled:
                    self._command_gripper(mapping.closed)
                trigger_sequence = self.latest_sample.sequence
            first_command = False
            deadline = tick + period
            while time.monotonic() < deadline and not self.stop_event.is_set():
                self._poll_exit()
                self._check_robot_state(self.rdk.Mode.NRT_JOINT_POSITION)
                newer = self.leader.latest()
                if newer is not None:
                    self._validate_sample(newer, previous)
                    self.latest_sample = newer
                    previous = newer
                self._validate_sample(self.latest_sample, previous)
                self.stop_event.wait(min(0.02, max(0.0, deadline - time.monotonic())))
        self._raise_worker_error()

    def run(self):
        try:
            print("Ensure the Rizon4 is operational and in IDLE mode.")
            print("Release the E-stop and clear faults manually; this program will not enable or recover the robot.")
            if self.grippers_enabled:
                if not self._wait_for_key(
                        "Clear the GN01 workspace. Press Enter to configure the gripper and "
                        "Tool; q aborts."):
                    return
                self._setup_gripper()

            self.leader.thread.start()
            print("Position the UArm, release its trigger, then hold still.")
            if self._wait_for_key("Press Enter to calibrate the UArm; q aborts."):
                self.leader.request_calibration()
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
        if self._control_mode_entered and self.robot is not None:
            try:
                started = time.monotonic()
                self.robot.Stop()
                elapsed = time.monotonic() - started
                if elapsed > 1.0 / self.rate:
                    print(f"[INFO] Robot.Stop completed in {elapsed:.3f}s")
            except Exception as exc:
                print(f"[WARN] best-effort Robot.Stop failed: {exc}", file=sys.stderr)
        if self._gripper_commanded and self.gripper is not None:
            try:
                self.gripper.Stop()
            except Exception as exc:
                print(f"[WARN] best-effort Gripper.Stop failed: {exc}", file=sys.stderr)
        if self.leader is not None:
            try:
                self.leader.close()
            except Exception as exc:
                print(f"[WARN] UArm cleanup failed: {exc}", file=sys.stderr)
        self.leader = None
        self.gripper = None
        self.tool = None
        self.robot = None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-sn", required=True, help="Rizon4 robot serial number")
    parser.add_argument("--port", default="/dev/ttyUSB0", help="UArm serial device")
    parser.add_argument("--gripper-name",
                        help="Exact GN01 device name from Flexiv Elements > Settings > Device")
    parser.add_argument("--tool-name", help="Configured tool name (defaults to gripper name)")
    parser.add_argument("--rate", type=float, default=50.0,
                        help="Joint target dispatch frequency, in [0.1, 100] Hz")
    parser.add_argument("--leader-rate", type=float, default=50.0,
                        help="Requested full-frame acquisition frequency, in [0.1, 100] Hz")
    parser.add_argument("--serial-timeout", type=float, default=0.025)
    parser.add_argument("--sample-timeout", type=float, default=0.25)
    parser.add_argument("--first-sample-timeout", type=float, default=2.0)
    parser.add_argument("--start-tolerance", type=float, default=0.05)
    parser.add_argument("--max-joint-step", type=float, default=0.35)
    parser.add_argument("--max-joint-offset", type=float, default=MAX_JOINT_OFFSET)
    parser.add_argument("--max-joint-velocity", type=float, default=DEFAULT_MAX_JOINT_VELOCITY)
    parser.add_argument("--max-joint-acceleration", type=float,
                        default=DEFAULT_MAX_JOINT_ACCELERATION)
    parser.add_argument("--no-grippers", action="store_true",
                        help="Skip GN01 and Tool setup, and disable trigger control")
    parser.add_argument("--init-grippers", action="store_true",
                        help="Call Gripper.Init before UArm calibration")
    parser.add_argument("--debug-angles", action="store_true")
    args = parser.parse_args(argv)
    for name in ("robot_sn", "port"):
        if not getattr(args, name).strip():
            parser.error(f"--{name.replace('_', '-')} must not be empty")
    if not args.no_grippers and (not args.gripper_name or not args.gripper_name.strip()):
        parser.error("--gripper-name is required unless --no-grippers is set")
    if args.tool_name is not None and not args.tool_name.strip():
        parser.error("--tool-name must not be empty")
    if args.init_grippers and args.no_grippers:
        parser.error("--init-grippers cannot be combined with --no-grippers")
    try:
        _validate_options(**{
            name: getattr(args, name) for name in (
                "rate", "leader_rate", "serial_timeout", "sample_timeout",
                "first_sample_timeout", "start_tolerance", "max_joint_step",
                "max_joint_offset", "max_joint_velocity", "max_joint_acceleration",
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

    def request_stop(signum, frame):
        stop_event.set()

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.signal(signum, request_stop)
        teleoperator = SingleRealTeleoperator(
            robot_sn=args.robot_sn, port=args.port,
            gripper_name=args.gripper_name, tool_name=args.tool_name,
            rate=args.rate, leader_rate=args.leader_rate,
            serial_timeout=args.serial_timeout, sample_timeout=args.sample_timeout,
            first_sample_timeout=args.first_sample_timeout,
            start_tolerance=args.start_tolerance, max_joint_step=args.max_joint_step,
            max_joint_offset=args.max_joint_offset,
            max_joint_velocity=args.max_joint_velocity,
            max_joint_acceleration=args.max_joint_acceleration,
            grippers=not args.no_grippers, init_grippers=args.init_grippers,
            debug_angles=args.debug_angles, stop_event=stop_event,
        )
        teleoperator.run()
    except (KeyboardInterrupt, _StopRequested):
        stop_event.set()
    except Exception as exc:
        stop_event.set()
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if teleoperator is not None:
            teleoperator.close()
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
