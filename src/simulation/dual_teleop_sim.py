"""Two USB UArm leaders controlling a dual Flexiv simulation.

Run: python dual_teleop_sim.py --left-port /dev/ttyUSB0 --right-port /dev/ttyUSB1
"""

import argparse
from pathlib import Path
from queue import Queue
import re
import select
import sys
from threading import Event, Lock, Thread
import time

import gymnasium as gym
import mani_skill.envs  # Register scenes and robots.
import numpy as np
import serial
import sapien

from mani_skill.agents.robots.flexiv_rizon4.flexiv_rizon4 import FlexivRizon4


TRIGGER_PRESS_ANGLE = np.deg2rad(-40.)
TRIGGER_RELEASE_ANGLE = np.deg2rad(-30.)
PWM_MIN = 350
PWM_MAX = 2650
DEFAULT_SERIAL_TIMEOUT = 0.025
SERVO_FRAME_RE = re.compile(rb"#(?P<servo>\d{3})P(?P<pwm>\d{4})!")
SERVO_CHANNEL_RE = re.compile(rb"#(?P<servo>\d{3})P")
SERVO_TEXT_RE = re.compile(r"#(?P<servo>\d{3})P(?P<pwm>\d{4})!?")
PRAD_COMMAND_RE = re.compile(r"#(?P<servo>\d{3})PRAD!")
SERVO_QUERY_COMMANDS = tuple(
    f"#{servo:03d}PRAD!".encode("ascii") for servo in range(8)
)

SIDES = ("left", "right")
AGENT_IDS = {"left": "flexiv_rizon4-0", "right": "flexiv_rizon4-1"}
# Radians, joint1..joint7. These are the default dual-arm preparation poses.
INIT_ARM_QPOS = {
    "left": [1.57, -0.6, 0.0, 1.8, 0.0, 0.8, 0.0],
    "right": [1.57, -0.6, 0.0, 1.8, 0.0, 0.8, 0.0],
}
ARM_MAPPING = {
    "left": dict(
        servo_indices=[0, 1, 2, 3, 4, 5, 6],
        joint_signs=[1, -1, 1, 1, 1, 1, 1],
        joint_scales=[1.] * 7,
    ),
    "right": dict(
        servo_indices=[0, 1, 2, 3, 4, 5, 6],
        joint_signs=[1, -1, 1, 1, 1, 1, 1],
        joint_scales=[1.] * 7,
    ),
}


def _arm_joint_indices(agent):
    return np.array([
        agent.robot.active_joints_map[name].active_index[0].item()
        for name in agent.arm_joint_names
    ], dtype=int)


class TriggerState:
    """Per-arm trigger hysteresis with one toggle per press."""

    def __init__(self):
        self.closed = False
        self.pressed = False

    def update(self, angle):
        if not self.pressed and angle <= TRIGGER_PRESS_ANGLE:
            self.closed = not self.closed
            self.pressed = True
        elif self.pressed and angle >= TRIGGER_RELEASE_ANGLE:
            self.pressed = False
        return -1. if self.closed else 1.

    def reset_press(self):
        self.pressed = False


class PoseMapping:
    """Shared leader-pose parsing and follower joint output state."""

    def __init__(self, agent, mapping, max_joint_speed=0.):
        arm = agent.controller.controllers["arm"]
        self.initial = arm.qpos[0].detach().cpu().numpy().copy()
        self.low = arm.single_action_space.low.copy()
        self.high = arm.single_action_space.high.copy()
        if self.initial.shape != (7,):
            raise ValueError("Each follower must have seven arm joints")
        self.indices = np.asarray(mapping["servo_indices"], dtype=int)
        self.signs = np.asarray(mapping["joint_signs"], dtype=np.float32)
        self.scales = np.asarray(mapping["joint_scales"], dtype=np.float32)
        if (sorted(self.indices.tolist()) != list(range(7))
                or self.signs.shape != (7,) or not np.isin(self.signs, [-1, 1]).all()
                or self.scales.shape != (7,) or not np.isfinite(self.scales).all()):
            raise ValueError("Invalid arm mapping: expected seven channels, signs and finite scales")
        if max_joint_speed is None:
            max_joint_speed = 0.
        if not np.isfinite(max_joint_speed) or max_joint_speed < 0:
            raise ValueError("--max-joint-speed must be finite and non-negative")
        self.max_joint_speed = float(max_joint_speed)
        self.trigger = TriggerState()
        self.target_arm_action = self.initial.copy()
        self.output_arm_action = self.initial.copy()
        self.action = np.r_[self.initial, 1.].astype(np.float32)

    @property
    def closed(self):
        return self.trigger.closed

    @closed.setter
    def closed(self, value):
        self.trigger.closed = bool(value)

    @property
    def pressed(self):
        return self.trigger.pressed

    @pressed.setter
    def pressed(self, value):
        self.trigger.pressed = bool(value)

    def parse_pose(self, pose):
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape != (8,) or not np.isfinite(pose).all():
            raise ValueError("Expected eight finite servo offsets in radians")
        offsets = pose[:7][self.indices] * self.signs * self.scales
        return offsets, float(pose[7])

    def _set_target(self, target):
        self.target_arm_action = np.clip(target, self.low, self.high).astype(
            np.float32, copy=False
        )
        if self.max_joint_speed <= 0:
            self.output_arm_action = self.target_arm_action.copy()

    def _sync_action(self, gripper_action):
        self.action[:7] = np.clip(
            self.output_arm_action, self.low, self.high
        )
        self.action[7] = gripper_action

    def advance(self, dt):
        """Advance the output toward its target by at most speed * dt."""
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and non-negative")
        if self.max_joint_speed > 0 and dt > 0:
            max_delta = self.max_joint_speed * dt
            delta = np.clip(
                self.target_arm_action - self.output_arm_action,
                -max_delta,
                max_delta,
            )
            self.output_arm_action = np.clip(
                self.output_arm_action + delta, self.low, self.high
            ).astype(np.float32, copy=False)
        self._sync_action(self.action[7])
        return self.action.copy()

    def hold_current_target(self):
        """Discard a stale target while preserving the current smoothed output."""
        self.target_arm_action = self.output_arm_action.copy()
        self._sync_action(self.action[7])


class ArmMapping(PoseMapping):
    """Joint-offset action strategy for one follower."""

    def __init__(self, agent, mapping, max_joint_speed=0.):
        super().__init__(agent, mapping, max_joint_speed=max_joint_speed)

    def convert(self, pose):
        offsets, trigger_angle = self.parse_pose(pose)
        gripper_action = self.trigger.update(trigger_angle)
        self._set_target(self.initial + offsets)
        self._sync_action(gripper_action)
        return self.action.copy()


class SingleArmWorldMapping(PoseMapping):
    """Replay the working upright single-arm TCP motion at a mounted arm's origin.

    The leader still uses the single-arm channel order/signs. FK produces its
    virtual single-arm TCP displacement in world axes; IK realizes that motion
    at the mounted follower while preserving its initial TCP orientation offset.
    """

    def __init__(self, agent, mapping, max_joint_speed=0.):
        super().__init__(agent, mapping, max_joint_speed=max_joint_speed)
        self.label = f"{agent.uid}-{agent._agent_idx}"
        self.model = agent.robot.create_pinocchio_model()
        self.link_index = agent.tcp.index
        self.arm_indices = np.array([
            agent.robot.active_joints_map[name].active_index[0].item()
            for name in agent.arm_joint_names
        ], dtype=int)
        self.seed = agent.robot.qpos[0].detach().cpu().numpy().astype(np.float64).copy()
        self.mask = np.zeros(len(self.seed), dtype=np.int32)
        self.mask[self.arm_indices] = 1
        self.reference = self.seed.copy()
        self.reference[self.arm_indices] = FlexivRizon4.DEFAULT_ARM_QPOS
        self.reference_initial = self.fk(self.reference)
        self.root = agent.robot.pose.sp
        self.world_initial = self.root * self.fk(self.seed)
        self.last_target_world = self.world_initial
        self.last_ik_success = True
        self.last_warning_time = -float("inf")

    def fk(self, qpos):
        self.model.compute_forward_kinematics(qpos)
        return self.model.get_link_pose(self.link_index)

    def target_world(self, pose):
        offsets, _ = self.parse_pose(pose)
        return self._target_world_from_offsets(offsets)

    def _target_world_from_offsets(self, offsets):
        reference = self.reference.copy()
        reference[self.arm_indices] = np.clip(
            self.reference[self.arm_indices] + offsets, self.low, self.high)
        reference_pose = self.fk(reference)
        delta_rotation = (sapien.Pose(q=reference_pose.q)
                          * sapien.Pose(q=self.reference_initial.q).inv())
        orientation = delta_rotation * sapien.Pose(q=self.world_initial.q)
        return sapien.Pose(
            p=self.world_initial.p + reference_pose.p - self.reference_initial.p,
            q=orientation.q,
        )

    def convert(self, pose):
        offsets, trigger_angle = self.parse_pose(pose)
        gripper_action = self.trigger.update(trigger_angle)
        self.last_target_world = self._target_world_from_offsets(offsets)
        result, success, _ = self.model.compute_inverse_kinematics(
            self.link_index, self.root.inv() * self.last_target_world,
            initial_qpos=self.seed, active_qmask=self.mask,
            eps=1e-5, max_iterations=150, dt=0.5, damp=1e-5,
        )
        arm_result = result[self.arm_indices]
        self.last_ik_success = bool(
            success and np.isfinite(arm_result).all()
            and np.all(arm_result >= self.low - 1e-6)
            and np.all(arm_result <= self.high + 1e-6)
        )
        if self.last_ik_success:
            self._set_target(np.clip(arm_result, self.low, self.high))
            self.seed[self.arm_indices] = self.target_arm_action
        else:
            # Never clip an invalid IK solution into an unrelated TCP movement.
            if time.monotonic() - self.last_warning_time >= 2.:
                print(f"[WARN] {self.label} target is unreachable or outside joint limits; "
                      "holding its last arm target. Move leader toward its reference pose.")
                self.last_warning_time = time.monotonic()
        self._sync_action(gripper_action)
        return self.action.copy()

    def hold_current_target(self):
        super().hold_current_target()
        self.seed[self.arm_indices] = self.output_arm_action


class SerialLeader:
    """Single-arm serial acquisition strategy, with independent state per side."""

    def __init__(self, side, port, rate, stop_event, errors, debug_angles=False,
                 serial_timeout=DEFAULT_SERIAL_TIMEOUT):
        if not np.isfinite(serial_timeout) or serial_timeout <= 0:
            raise ValueError("--serial-timeout must be finite and positive")
        self.side = side
        self.SERIAL_PORT = port
        self.BAUDRATE = 115200
        self.num_servos = 8
        self.rate = rate
        self.serial_timeout = float(serial_timeout)
        self.stop_event = stop_event
        self.errors = errors
        self.debug_angles = debug_angles
        self.calibration_requested = Event()
        self.calibrated = Event()
        self._pose_lock = Lock()
        self._latest_arm_pos = None
        self._pose_version = 0
        self._calibration_generation = 0
        self._calibration_requested_gen = -1
        self.zero_angles = np.zeros(self.num_servos, dtype=np.float64)
        self._last_valid_angles = np.zeros(self.num_servos, dtype=np.float64)
        self._consecutive_frame_errors = 0
        self.actual_hz = 0.0
        self.dropped_reads = 0
        self._last_sample_time = None
        self._last_drop_warning_time = -float("inf")
        self._last_debug_time = -float("inf")
        self._rx_buf = bytearray()
        self._closed = False
        self.ser = serial.Serial(self.SERIAL_PORT, self.BAUDRATE,
                                 timeout=0.001, write_timeout=0.5)
        self.thread = Thread(target=self.angle_stream_loop, args=(self.default_sender,),
                             name=f"{side}-serial", daemon=True)
        try:
            self._init_servos()
        except Exception:
            self.close()
            raise

    def _flush_input(self, reset_port=True):
        self._rx_buf.clear()
        if not reset_port:
            return
        reset_fn = getattr(self.ser, "reset_input_buffer", None)
        if reset_fn is not None:
            try:
                reset_fn()
            except (serial.SerialException, OSError):
                pass

    def _init_servos(self):
        try:
            self.send_command("#000PVER!")
        except TimeoutError as exc:
            print(f"[WARN] {self.side}: firmware version response unavailable: {exc}")
        for i in range(self.num_servos):
            self.send_command("#000PCSK!")
            self.send_command(f"#{i:03d}PULK!")
        self._flush_input(reset_port=True)
        print(f"[INFO] {self.side}: Servos unlocked; waiting for manual calibration")

    def _write_command(self, command):
        self.ser.write(command)

    def _pop_frame(self):
        end = self._rx_buf.find(b"!")
        if end < 0:
            if len(self._rx_buf) > 256:
                marker = self._rx_buf.rfind(b"#")
                if marker >= 0:
                    del self._rx_buf[:marker]
                else:
                    self._rx_buf.clear()
            return None
        frame = bytes(self._rx_buf[:end + 1])
        del self._rx_buf[:end + 1]
        marker = frame.rfind(b"#")
        return frame[marker:] if marker >= 0 else None

    def _read_frame_until(self, deadline, expected_servo=None):
        while not self.stop_event.is_set() and time.monotonic() < deadline:
            while True:
                frame = self._pop_frame()
                if frame is None:
                    break
                if expected_servo is None:
                    return frame
                channel_match = SERVO_CHANNEL_RE.match(frame)
                if channel_match is None:
                    continue
                channel = int(channel_match.group("servo"))
                if channel != expected_servo:
                    continue
                return frame

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            waiting = getattr(self.ser, "in_waiting", None)
            if waiting is None:
                read_all = getattr(self.ser, "read_all", None)
                chunk = read_all() if read_all is not None else self.ser.read(1)
            else:
                chunk = self.ser.read(max(1, waiting))
            if chunk:
                self._rx_buf.extend(chunk)
            elif waiting is None:
                time.sleep(min(0.001, remaining))
        return None

    def _read_response(self, timeout=0.05, expected_servo=None):
        frame = self._read_frame_until(time.monotonic() + timeout, expected_servo)
        if frame is None:
            target = "" if expected_servo is None else f" for servo {expected_servo:03d}"
            raise TimeoutError(f"{self.side}{target}: serial response timed out")
        return frame

    def send_command(self, command):
        encoded = command.encode("ascii")
        self._write_command(encoded)
        if command.endswith(("PCSK!", "PULK!")):
            time.sleep(0.001)
            return ""
        servo_match = PRAD_COMMAND_RE.fullmatch(command)
        expected_servo = None if servo_match is None else int(servo_match.group(1))
        return self._read_response(expected_servo=expected_servo).decode(
            "ascii", errors="ignore"
        )

    @staticmethod
    def _pwm_value_to_angle(pwm, pwm_min=500, pwm_max=2500, angle_range=270):
        low = min(PWM_MIN, pwm_min)
        high = max(PWM_MAX, pwm_max)
        if not low <= pwm <= high:
            return None
        return (pwm - pwm_min) / (pwm_max - pwm_min) * angle_range

    def pwm_to_angle(self, response_str, servo_num, pwm_min=500, pwm_max=2500,
                     angle_range=270):
        match = SERVO_TEXT_RE.search(response_str)
        if match is None:
            return None
        if int(match.group("servo")) != servo_num:
            return None
        pwm = int(match.group("pwm"))
        return self._pwm_value_to_angle(
            pwm, pwm_min=pwm_min, pwm_max=pwm_max, angle_range=angle_range
        )

    def _query_servo_pwm(self, servo_num, timeout=None):
        if timeout is None:
            timeout = self.serial_timeout
        self._flush_input(reset_port=True)
        self._write_command(SERVO_QUERY_COMMANDS[servo_num])
        deadline = time.monotonic() + timeout
        while not self.stop_event.is_set() and time.monotonic() < deadline:
            frame = self._read_frame_until(deadline, expected_servo=servo_num)
            if frame is None:
                break
            match = SERVO_FRAME_RE.fullmatch(frame)
            if match is None:
                raise ValueError(
                    f"{self.side} servo {servo_num:03d}: invalid response {frame!r}"
                )
            pwm = int(match.group("pwm"))
            if not PWM_MIN <= pwm <= PWM_MAX:
                raise ValueError(
                    f"{self.side} servo {servo_num:03d}: PWM {pwm} outside "
                    f"{PWM_MIN}..{PWM_MAX}"
                )
            return pwm
        raise TimeoutError(
            f"{self.side} servo {servo_num:03d}: response timed out"
        )

    def read_angles(self):
        angles = []
        for i in range(self.num_servos):
            try:
                pwm = self._query_servo_pwm(i)
            except (TimeoutError, ValueError) as exc:
                self._flush_input(reset_port=True)
                raise ValueError(str(exc)) from exc
            angle = self._pwm_value_to_angle(pwm)
            if angle is None or not np.isfinite(angle):
                raise ValueError(
                    f"{self.side} servo {i:03d}: invalid PWM {pwm}"
                )
            angles.append(angle)
        return np.asarray(angles, dtype=np.float64)

    def pause_for_recalibration(self):
        """Invalidate calibration and pause sampling until Enter confirms zeroing."""
        with self._pose_lock:
            self.calibrated.clear()
            self.calibration_requested.clear()
            self._calibration_generation += 1
            self._calibration_requested_gen = -1
            self._latest_arm_pos = None
            # Invalidate the last published version while retaining monotonicity.
            self._pose_version += 1
            return self._pose_version

    def request_calibration(self, force=False):
        if self._closed:
            with self._pose_lock:
                return self._pose_version
        if force:
            with self._pose_lock:
                self.calibrated.clear()
                self._calibration_generation += 1
                self._calibration_requested_gen = self._calibration_generation
                self._latest_arm_pos = None
                self._pose_version += 1
                generation = self._calibration_generation
                version = self._pose_version
                self.calibration_requested.set()
            print(
                f"[INFO] {self.side}: Recalibration requested "
                f"(generation {generation})"
            )
            return version
        with self._pose_lock:
            if self.calibrated.is_set():
                already_calibrated = True
            else:
                already_calibrated = False
                self._calibration_requested_gen = self._calibration_generation
                self.calibration_requested.set()
            version = self._pose_version
        if already_calibrated:
            print(f"[INFO] {self.side}: Already calibrated; teleoperation active")
        return version

    def _calibrate_servos(self):
        # Commit only a complete reference; a failed channel leaves it unchanged.
        with self._pose_lock:
            if self._calibration_requested_gen != self._calibration_generation:
                return False
            calibration_generation = self._calibration_generation
        reference = self.read_angles()
        with self._pose_lock:
            if (calibration_generation != self._calibration_generation
                    or self.stop_event.is_set() or self._closed):
                return False
            self.zero_angles = np.asarray(reference, dtype=np.float64)
            self._last_valid_angles = self.zero_angles.copy()
            self._consecutive_frame_errors = 0
            self._last_sample_time = None
            self.calibrated.set()
        print(f"[INFO] {self.side}: Calibration complete; waiting for both leaders before following")
        return True

    def _read_angles_with_fallback(self):
        angles = self._last_valid_angles.copy()
        frame_failed = False
        for servo_num in range(self.num_servos):
            if self.stop_event.is_set():
                return None
            try:
                pwm = self._query_servo_pwm(servo_num)
                angle = self._pwm_value_to_angle(pwm)
                if angle is None or not np.isfinite(angle):
                    raise ValueError(
                        f"{self.side} servo {servo_num:03d}: invalid PWM {pwm}"
                    )
                angles[servo_num] = angle
            except serial.SerialException:
                raise
            except (TimeoutError, ValueError) as exc:
                if self.stop_event.is_set():
                    return None
                frame_failed = True
                self.dropped_reads += 1
                self._flush_input(reset_port=True)
                now = time.monotonic()
                if now - self._last_drop_warning_time >= 2.:
                    print(f"[WARN] {exc}; holding its last valid angle")
                    self._last_drop_warning_time = now

        if frame_failed:
            self._consecutive_frame_errors += 1
            if self._consecutive_frame_errors >= 10:
                raise RuntimeError(
                    f"{self.side}: {self._consecutive_frame_errors} consecutive "
                    "frames contained serial read failures"
                )
        else:
            self._consecutive_frame_errors = 0
        self._last_valid_angles = angles
        return angles

    def _update_sampling_rate(self):
        now = time.monotonic()
        if self._last_sample_time is not None:
            delta = now - self._last_sample_time
            if delta > 0:
                instant_hz = 1. / delta
                self.actual_hz = (
                    instant_hz if self.actual_hz <= 0.
                    else 0.2 * instant_hz + 0.8 * self.actual_hz
                )
        self._last_sample_time = now

    def publish_arm_pos(self, arm_pos, calibration_generation=None):
        pose = np.asarray(arm_pos, dtype=np.float64).copy()
        if pose.shape != (self.num_servos,) or not np.isfinite(pose).all():
            raise ValueError("Expected eight finite servo offsets in radians")
        with self._pose_lock:
            if (calibration_generation is not None
                    and calibration_generation != self._calibration_generation):
                return False
            if not self.calibrated.is_set():
                return False
            self._latest_arm_pos = pose
            self._pose_version += 1
        return True

    def get_latest_arm_pos(self, timeout=0.0):
        del timeout  # Kept for compatibility with the former Queue API.
        with self._pose_lock:
            if self._latest_arm_pos is None:
                return None
            return self._latest_arm_pos.copy()

    def latest(self):
        """Compatibility alias for callers using the older sample API."""
        return self.get_latest_arm_pos()

    def get_latest_arm_pos_snapshot(self):
        """Return a non-consuming pose copy and its publication version."""
        with self._pose_lock:
            if self._latest_arm_pos is None:
                return None, self._pose_version
            return self._latest_arm_pos.copy(), self._pose_version

    def default_sender(self, arm_pos):
        now = time.monotonic()
        if self.debug_angles and now - self._last_debug_time >= 1.:
            print(
                f"[{self.side} | {self.actual_hz:.1f} Hz | "
                f"drop={self.dropped_reads}] Angles(deg): "
                f"{np.degrees(arm_pos)}"
            )
            self._last_debug_time = now

    def angle_stream_loop(self, on_send):
        period = max(1.0 / self.rate, 1e-6)
        next_time = time.monotonic()
        try:
            while not self.stop_event.is_set():
                if not self.calibrated.is_set():
                    if not self.calibration_requested.wait(timeout=0.1):
                        continue
                    if self.stop_event.is_set():
                        break
                    self.calibration_requested.clear()
                    try:
                        if not self._calibrate_servos():
                            continue
                    except (TimeoutError, ValueError) as exc:
                        if self.stop_event.is_set():
                            break
                        print(f"[ERROR] {exc}. Hold UArm still and press Enter to retry.")
                        continue
                    next_time = time.monotonic()
                with self._pose_lock:
                    calibration_generation = self._calibration_generation
                raw_angles = self._read_angles_with_fallback()
                if raw_angles is None or self.stop_event.is_set():
                    break
                arm_pos = np.radians(raw_angles - self.zero_angles)
                self._update_sampling_rate()
                if not self.publish_arm_pos(arm_pos, calibration_generation):
                    continue
                on_send(list(arm_pos))
                next_time += period
                sleep_dt = next_time - time.monotonic()
                if sleep_dt > 0:
                    self.stop_event.wait(sleep_dt)
                else:
                    next_time = time.monotonic()
        except serial.SerialException as exc:
            if not self.stop_event.is_set():
                self.errors.put((self.side, exc))
                self.stop_event.set()
        except Exception as exc:
            if not self.stop_event.is_set():
                self.errors.put((self.side, exc))
                self.stop_event.set()

    def _cancel_io(self):
        for method_name in ("cancel_read", "cancel_write"):
            method = getattr(self.ser, method_name, None)
            if method is not None:
                try:
                    method()
                except (serial.SerialException, OSError):
                    pass

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        self.calibration_requested.set()
        self._cancel_io()
        if self.thread.ident is not None:
            self.thread.join(timeout=1.)
            if self.thread.is_alive():
                self._cancel_io()
                self.thread.join(timeout=1.)
        try:
            self.ser.close()
        except (serial.SerialException, OSError):
            pass


class DualServoTeleoperatorSim:
    """Two serial producers and one simulation consumer, using single-arm defaults.

    Rendering and terminal polling stay on the main thread. Both leaders must
    finish calibration; each follower retains its own reference and trigger.
    """

    def __init__(self, scene="FlexivDualArm-v1", left_port="/dev/ttyUSB0",
                 right_port="/dev/ttyUSB1", rate=50., headless=False,
                 mapping_mode="joint", debug_angles=False, render_rate=30.,
                 render_hz=None, max_joint_speed=0.,
                 serial_timeout=DEFAULT_SERIAL_TIMEOUT):
        if mapping_mode not in ("single-world", "joint"):
            raise ValueError("Unknown mapping mode")
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("--rate must be finite and positive")
        if max_joint_speed is None:
            max_joint_speed = 0.
        if not np.isfinite(max_joint_speed) or max_joint_speed < 0:
            raise ValueError("--max-joint-speed must be finite and non-negative")
        if render_hz is not None:
            render_rate = render_hz
        if not np.isfinite(render_rate) or render_rate < 0:
            raise ValueError("--render-rate must be finite and non-negative")
        if not np.isfinite(serial_timeout) or serial_timeout <= 0:
            raise ValueError("--serial-timeout must be finite and positive")
        if Path(left_port).resolve() == Path(right_port).resolve():
            raise ValueError("Left and right leaders require different serial ports")
        self.scene = scene
        self.robot_uids = ("flexiv_rizon4", "flexiv_rizon4")
        self.control_mode = "pd_joint_pos"
        self.rate = rate
        self.serial_timeout = float(serial_timeout)
        self.debug_angles = debug_angles
        self.max_joint_speed = float(max_joint_speed)
        self.render_rate = render_rate
        self.render_hz = render_rate
        self.render_enabled = not headless and render_rate > 0
        self.stop_event = Event()
        self.errors = Queue()
        self.leaders = {}
        self.env = None
        self.headless = headless
        self.control_steps = 0
        self.actual_control_hz = 0.0
        self._last_control_time = None
        self._last_control_debug_time = -float("inf")
        self._last_action = None
        self._consumed_pose_versions = {side: 0 for side in SIDES}
        self._tracking_ready = False
        self._next_render_time = time.monotonic()
        self._closed = False
        try:
            self.env = gym.make(
                self.scene, robot_uids=self.robot_uids,
                obs_mode="state", control_mode=self.control_mode, sim_backend="cpu",
                render_backend="sapien_cuda" if self.render_enabled else "none",
                render_mode="human" if self.render_enabled else None,
                sim_config=dict(default_materials_config=dict(
                    static_friction=10., dynamic_friction=10., restitution=0.)),
                # Keep scene camera/shader defaults for dual-arm viewer picking.
            )
            self.env.reset(seed=0)
            agents = getattr(self.env.unwrapped.agent, "agents_dict", {})
            if set(agents) != set(AGENT_IDS.values()):
                raise ValueError(f"Scene {scene!r} must support two Flexiv Rizon4 agents")
            self._set_custom_init_pose(agents)
            mapper_type = SingleArmWorldMapping if mapping_mode == "single-world" else ArmMapping
            self.mappings = {
                side: mapper_type(
                    agents[AGENT_IDS[side]], ARM_MAPPING[side],
                    max_joint_speed=self.max_joint_speed,
                )
                for side in SIDES
            }
            self._last_action = {
                AGENT_IDS[side]: self.mappings[side].action.copy()
                for side in SIDES
            }
            print(f"[INFO] Arm mapping mode: {mapping_mode}")
            for side, port in zip(SIDES, (left_port, right_port)):
                self.leaders[side] = SerialLeader(
                    side, port, self.rate, self.stop_event, self.errors,
                    debug_angles=debug_angles,
                    serial_timeout=self.serial_timeout,
                )
        except Exception:
            self.close()
            raise

    def _set_custom_init_pose(self, agents):
        """Set configured arm poses while preserving each gripper state."""
        for side in SIDES:
            agent = agents[AGENT_IDS[side]]
            arm_controller = agent.controller.controllers["arm"]
            init_qpos = np.asarray(INIT_ARM_QPOS[side], dtype=np.float64)
            low = arm_controller.single_action_space.low
            high = arm_controller.single_action_space.high
            if (init_qpos.shape != (7,) or not np.isfinite(init_qpos).all()
                    or np.any(init_qpos < low) or np.any(init_qpos > high)):
                raise ValueError(
                    f"INIT_ARM_QPOS[{side!r}] must contain seven finite values "
                    "within the arm controller joint limits"
                )
            qpos = agent.robot.get_qpos()[0].detach().cpu().numpy().copy()
            qpos[_arm_joint_indices(agent)] = init_qpos.astype(qpos.dtype)
            agent.reset(qpos)
            agent.controller.reset()

    def request_calibration(self):
        if all(leader.calibrated.is_set() for leader in self.leaders.values()):
            if self._tracking_ready:
                print("[INFO] Already calibrated; teleoperation active")
            else:
                print("[INFO] Both leaders are calibrated; waiting for fresh pose samples")
            return
        for leader in self.leaders.values():
            if not leader.calibrated.is_set():
                leader.request_calibration()

    def request_recalibration(self):
        """Pause following and invalidate calibration until Enter confirms new zero."""
        if self.stop_event.is_set() or not self.leaders:
            return
        self._tracking_ready = False
        self._last_action = None
        self._last_control_time = None
        for mapping in self.mappings.values():
            # Keep the current filtered output while paused; clear any latched
            # trigger press so releasing triggers before Enter stays clean.
            mapping.hold_current_target()
            mapping.trigger.reset_press()
        self._consumed_pose_versions = {
            side: self.leaders[side].pause_for_recalibration()
            for side in SIDES
        }
        print(
            "[INFO] Recalibration paused. Position BOTH UArms at the reference pose, "
            "release BOTH gripper triggers, hold still, and press Enter to confirm."
        )

    def convert_pose_to_action(self, poses):
        for side, pose in poses.items():
            self.mappings[side].convert(pose)
        return {AGENT_IDS[side]: self.mappings[side].action.copy() for side in SIDES}

    def teleop_sim_handler(self, action, dwell=0.01):
        if self.env is None or action is None:
            return
        del dwell  # Kept for compatibility; control pacing belongs to the consumer loop.
        self.env.step(action)
        self.control_steps += 1
        now = time.monotonic()
        if self._last_control_time is not None:
            delta = now - self._last_control_time
            if delta > 0:
                instant_hz = 1. / delta
                self.actual_control_hz = (
                    instant_hz if self.actual_control_hz <= 0.
                    else 0.2 * instant_hz + 0.8 * self.actual_control_hz
                )
        self._last_control_time = now
        if self.debug_angles and now - self._last_control_debug_time >= 1.:
            print(f"[sim] Control loop: {self.actual_control_hz:.1f} Hz")
            self._last_control_debug_time = now

    def _render_if_due(self, now=None):
        if not self.render_enabled or self.env is None:
            return
        if now is None:
            now = time.monotonic()
        if now < self._next_render_time:
            return
        self.env.render()
        interval = 1.0 / self.render_rate
        self._next_render_time += interval
        if self._next_render_time <= now:
            self._next_render_time = now + interval

    def step_if_ready(self, on_pose=None):
        # Calibration and one fresh pose from each side gate stepping. After
        # that, a fresh serial sample is not required for every physics step.
        if not all(leader.calibrated.is_set() for leader in self.leaders.values()):
            return False
        poses = {}
        pose_versions = {}
        for side, leader in self.leaders.items():
            pose, version = leader.get_latest_arm_pos_snapshot()
            if pose is not None and version > self._consumed_pose_versions[side]:
                poses[side] = pose
                pose_versions[side] = version
        if not self._tracking_ready and set(poses) != set(SIDES):
            return False
        if poses:
            self.convert_pose_to_action(poses)
            for side, version in pose_versions.items():
                self._consumed_pose_versions[side] = version
        if not self._tracking_ready:
            self._tracking_ready = True
            print("[INFO] Both leaders have fresh poses; simulation following resumed")
        dt = 1.0 / self.rate
        self._last_action = {
            AGENT_IDS[side]: self.mappings[side].advance(dt)
            for side in SIDES
        }
        handler = self.teleop_sim_handler if on_pose is None else on_pose
        handler({uid: value.copy() for uid, value in self._last_action.items()})
        return True

    def pose_consumer_loop(self, on_pose):
        period = max(1.0 / self.rate, 1e-6)
        next_time = time.monotonic()
        print("Action Space Shape:", {
            uid: space.shape[0] for uid, space in self.env.action_space.spaces.items()
        })
        while not self.stop_event.is_set():
            # Poll input here so serial failures can stop the simulation promptly.
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    print("Terminal input closed; stopping without automatic calibration")
                    break
                command = line.strip().lower()
                if command == "q":
                    break
                if command == "r":
                    self.request_recalibration()
                    continue
                if command == "":
                    self.request_calibration()
                    continue
                print("[INFO] Unknown command. Press Enter to calibrate, "
                      "r + Enter to pause for recalibration, or q + Enter to stop.")
            if self.stop_event.is_set():
                break
            self.step_if_ready(on_pose)
            self._render_if_due()
            next_time += period
            sleep_dt = next_time - time.monotonic()
            if sleep_dt > 0:
                self.stop_event.wait(sleep_dt)
            else:
                next_time = time.monotonic()

    def run(self):
        try:
            for side, leader in self.leaders.items():
                print(f"[{side}] Starting angle reading thread...")
                leader.thread.start()
            print("Starting simulation control loop...")
            print("Simulation ready. Position BOTH UArms and release BOTH gripper triggers.")
            print("Keep BOTH UArms still, then press Enter IN THIS TERMINAL to calibrate and start following.")
            print("After calibration, press r + Enter to pause for recalibration (then Enter to confirm), or q + Enter to stop.")
            print("Left → flexiv_rizon4-0 (+Y); right → flexiv_rizon4-1 (-Y).")
            self.pose_consumer_loop(self.teleop_sim_handler)
        except KeyboardInterrupt:
            print("Received interrupt signal, preparing to stop...")
        finally:
            self.close()
            print("All threads stopped")
            print("Resource cleanup completed")
        if not self.errors.empty():
            side, exc = self.errors.get_nowait()
            raise RuntimeError(f"{side} serial acquisition stopped: {exc}") from exc

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        for leader in self.leaders.values():
            leader.close()
        self.leaders.clear()
        if self.env is not None:
            self.env.close()
            self.env = None


def main():
    parser = argparse.ArgumentParser(
        description="Dual robot arm teleoperation simulation program",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--scene", "-s", default="FlexivDualArm-v1", help="Scene supporting two Rizon4 agents")
    parser.add_argument("--left-port", default="/dev/ttyUSB0", help="Left UArm serial port")
    parser.add_argument("--right-port", default="/dev/ttyUSB1", help="Right UArm serial port")
    parser.add_argument("--rate", type=float, default=50.,
                        help="Target acquisition and physics control loop rate (Hz)")
    parser.add_argument("--render-rate", type=float, default=30.,
                        help="Visualization refresh rate in Hz; use 0 to disable rendering")
    parser.add_argument("--mapping-mode", choices=["joint", "single-world"], default="joint",
                        help="joint: same joint-offset strategy as single-arm teleop; single-world: optional TCP retargeting")
    parser.add_argument("--max-joint-speed", type=float, default=0.,
                        help="Maximum output joint speed in rad/s; 0 disables limiting")
    parser.add_argument("--serial-timeout", type=float, default=DEFAULT_SERIAL_TIMEOUT,
                        help="Per-servo serial read timeout in seconds (keep >= 0.02s for default Linux FTDI latency)")
    parser.add_argument("--debug-angles", action=argparse.BooleanOptionalAction, default=False,
                        help="Print calibrated servo offsets, actual Hz and dropped reads about once per second")
    parser.add_argument("--headless", action="store_true", help="Run CPU physics without a window (still requires terminal and leaders)")
    args = parser.parse_args()
    if not np.isfinite(args.max_joint_speed) or args.max_joint_speed < 0:
        parser.error("--max-joint-speed must be finite and non-negative")
    if not np.isfinite(args.serial_timeout) or args.serial_timeout <= 0:
        parser.error("--serial-timeout must be finite and positive")
    print("=" * 60)
    print("Dual robot arm teleoperation simulation program")
    print("Robot: flexiv_rizon4 + flexiv_rizon4")
    print(f"Scene: {args.scene}")
    print(f"Rate: {args.rate} Hz")
    print(f"Render rate: {args.render_rate} Hz")
    print(f"Max joint speed: {args.max_joint_speed} rad/s")
    print(f"Serial timeout: {args.serial_timeout:.3f} s")
    print(f"Serial port [left]: {args.left_port}")
    print(f"Serial port [right]: {args.right_port}")
    print("=" * 60)
    try:
        DualServoTeleoperatorSim(**vars(args)).run()
    except Exception as exc:
        import traceback
        print(f"Program runtime error: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
