"""Deterministic, hardware-free regression checks for real teleoperation."""

from collections import deque
from dataclasses import FrozenInstanceError
import io
import os
from queue import Queue
import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

import dual_teleop_real as teleop


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += max(0.0, seconds)


class FakeEvent:
    """A stop event whose timed waits advance a bounded virtual clock."""

    def __init__(self, clock):
        self.clock = clock
        self.flag = False
        self.waits = 0
        self.on_wait = None

    def is_set(self):
        return self.flag

    def set(self):
        self.flag = True

    def clear(self):
        self.flag = False

    def wait(self, timeout=None):
        self.waits += 1
        if self.waits > 2000:
            raise AssertionError("Unexpected unbounded wait in teleoperation")
        if not self.flag:
            self.clock.advance(timeout or 0.0)
            if self.on_wait:
                self.on_wait()
        return self.flag


class FakeSerial:
    """PySerial-shaped transport with independently delivered reply chunks."""

    def __init__(self, *args, clock=None, responder=None, **kwargs):
        self.clock = clock
        self.responder = responder or self.reply
        self.timeout = kwargs.get("timeout", 0.005)
        self.write_timeout = kwargs.get("write_timeout")
        self.options = kwargs
        self.chunks = deque()
        self.writes = []
        self.closed = False
        self.is_open = True
        self.cancelled = []
        self.close_count = 0

    @staticmethod
    def reply(command):
        if command.endswith("PRAD!"):
            return [f"#{command[1:4]}P1500!".encode("ascii")]
        return []

    @property
    def in_waiting(self):
        return len(self.chunks[0]) if self.chunks else 0

    def write(self, data):
        command = data.decode("ascii")
        self.writes.append(command)
        self.chunks.extend(self.responder(command))
        return len(data)

    def read(self, size=1):
        if not self.chunks:
            if self.clock:
                self.clock.advance(self.timeout)
            return b""
        chunk = self.chunks.popleft()
        if len(chunk) > size:
            self.chunks.appendleft(chunk[size:])
        return chunk[:size]

    def reset_input_buffer(self):
        self.chunks.clear()

    def cancel_read(self):
        self.cancelled.append("read")

    def cancel_write(self):
        self.cancelled.append("write")

    def close(self):
        self.close_count += 1
        self.closed = True
        self.is_open = False


class FakeRobot:
    def __init__(self, sn):
        self.sn = sn
        self.q = [0.1 * i for i in range(7)]
        self.calls = []
        self.is_fault = False
        self.is_operational = True
        self.current_mode = "IDLE"

    def fault(self):
        return self.is_fault

    def operational(self):
        return self.is_operational

    def states(self):
        return types.SimpleNamespace(q=list(self.q))

    def info(self):
        return types.SimpleNamespace(
            DoF=7, q_min=teleop.RIZON4_Q_MIN.tolist(),
            q_max=teleop.RIZON4_Q_MAX.tolist(),
            dq_max=teleop.RIZON4_QD_MAX.tolist(),
        )

    def mode(self):
        return self.current_mode

    def SwitchMode(self, mode):
        self.calls.append(("SwitchMode", mode))
        self.current_mode = mode

    def SendJointPosition(self, *args):
        self.calls.append(("SendJointPosition", args))

    def Stop(self):
        self.calls.append(("Stop",))
        self.current_mode = "IDLE"

    def Enable(self):
        self.calls.append(("Enable",))

    def ClearFault(self, *args):
        self.calls.append(("ClearFault",))


class FakeGripper:
    def __init__(self, robot):
        self.robot = robot
        self.calls = []
        self._params = types.SimpleNamespace(
            name="", min_width=0.0, max_width=0.1, min_vel=0.01, max_vel=0.2,
            min_force=5.0, max_force=40.0,
        )

    def Enable(self, name):
        self.calls.append(("Enable", name))
        self._params.name = name

    def params(self):
        return self._params

    def Move(self, *args):
        self.calls.append(("Move", args))

    def Init(self):
        self.calls.append(("Init",))

    def Stop(self):
        self.calls.append(("Stop",))


class FakeTool:
    def __init__(self, robot):
        self.calls = []
        self.current_name = ""

    def Switch(self, name):
        self.calls.append(("Switch", name))
        self.current_name = name

    def exist(self, name):
        return True

    def list(self):
        return ["Left Grav", "Right Grav", "Left TCP", "Right TCP"]

    def name(self):
        return self.current_name


class FakeRdk:
    Mode = types.SimpleNamespace(IDLE="IDLE", NRT_JOINT_POSITION="NRT_JOINT_POSITION")
    Robot = FakeRobot
    Gripper = FakeGripper
    Tool = FakeTool


@unittest.skipUnless(sys.platform == "linux", "real teleoperation is Linux-only")
class TeleopTestCase(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        timer = patch.object(teleop.time, "monotonic", self.clock.monotonic)
        timer.start()
        self.addCleanup(timer.stop)

    def make_teleop(self, **kwargs):
        devices = []
        event = kwargs.setdefault("stop_event", FakeEvent(self.clock))

        def open_serial(*args, **options):
            device = FakeSerial(*args, clock=self.clock, **options)
            devices.append(device)
            return device

        kwargs.setdefault("left_gripper_name", "Left Grav")
        kwargs.setdefault("right_gripper_name", "Right Grav")
        with patch.object(teleop.serial, "Serial", side_effect=open_serial):
            instance = teleop.DualRealTeleoperator(
                "left-sn", "right-sn", "/dev/fake-left", "/dev/fake-right",
                rdk=FakeRdk, **kwargs,
            )
        self.addCleanup(instance.close)
        # Normal unit tests never touch the runner's real stdin.
        instance._poll_exit = Mock(return_value=False)
        instance.wait_for_key = Mock(return_value=True)
        self.assertIs(instance.stop_event, event)
        return instance, devices

    def samples(self, offsets=None, sequence=1):
        values = np.zeros(8) if offsets is None else np.asarray(offsets, dtype=float)
        return {
            side: teleop.LeaderSample(values.copy(), self.clock.now, sequence)
            for side in teleop.SIDES
        }

    def arm(self, instance, offsets=None):
        with patch.object(instance, "_wait_for_start_samples",
                          side_effect=lambda: self.samples(offsets)):
            instance._arm_after_confirmation()

    def ready_control(self, **kwargs):
        instance, devices = self.make_teleop(**kwargs)
        self.arm(instance)
        instance._arm_after_confirmation = Mock()
        return instance, devices

    @staticmethod
    def sends(robot):
        return [call for call in robot.calls if call[0] == "SendJointPosition"]

    def run_until_stop(self, instance):
        try:
            instance.run_control()
        except teleop._StopRequested:
            self.assertTrue(instance.stop_event.is_set())


class SerialLeaderTests(TeleopTestCase):
    def make_leader(self, responder=None):
        event = FakeEvent(self.clock)
        device = FakeSerial(clock=self.clock, responder=responder)
        with patch.object(teleop.serial, "Serial", return_value=device):
            leader = teleop.SerialLeader(
                "left", "/dev/fake", 50.0, event, Queue(), serial_timeout=0.025
            )
        self.addCleanup(leader.close)
        return leader, device

    def test_immediate_replies_need_no_fixed_sleep_or_event_wait(self):
        leader, device = self.make_leader()
        with patch.object(teleop.time, "sleep", side_effect=AssertionError("fixed sleep")), \
                patch.object(leader.stop_event, "wait",
                             side_effect=AssertionError("fixed wait")):
            angles = leader.read_angles()
        np.testing.assert_allclose(angles, np.full(8, 135.0))
        self.assertEqual(len([c for c in device.writes if c.endswith("PRAD!")]), 8)

    def test_fragmented_coalesced_replies_filter_wrong_channel(self):
        def reply(command):
            if command.endswith("PRAD!"):
                correct = f"#{command[1:4]}P1600!".encode("ascii")
                return [b"#999P1000!" + correct[:5], correct[5:]]
            return []

        leader, _ = self.make_leader(reply)
        np.testing.assert_allclose(leader.read_angles(), np.full(8, 148.5))

    def test_missing_terminator_and_wrong_channel_timeout(self):
        for payload in (b"#000P1500", b"#999P1500!", b""):
            with self.subTest(payload=payload):
                leader, _ = self.make_leader(
                    lambda command: [payload] if command.endswith("PRAD!") else []
                )
                started = self.clock.now
                with self.assertRaises(TimeoutError):
                    leader.read_angles()
                self.assertLessEqual(self.clock.now - started, 0.026)

    def test_malformed_or_out_of_range_pwm_is_rejected(self):
        for payload in (b"#000P0499!", b"#000P2501!", b"#000P1x00!", b"#000P15000!"):
            with self.subTest(payload=payload):
                leader, _ = self.make_leader(
                    lambda command: [payload] if command.endswith("PRAD!") else []
                )
                with self.assertRaises(ValueError):
                    leader.read_angles()

    def test_same_channel_non_ascii_reply_raises_contextual_value_error(self):
        leader, _ = self.make_leader(
            lambda command: [b"#000P15\xff0!"] if command.endswith("PRAD!") else []
        )
        with self.assertRaisesRegex(ValueError, "left servo 000: invalid non-ASCII"):
            leader.read_angles()

    def test_initialization_does_not_require_ack_and_preserves_commands(self):
        _, device = self.make_leader()
        self.assertEqual(device.writes[0], "#000PVER!")
        self.assertEqual(device.writes.count("#000PCSK!"), 8)
        self.assertEqual([c for c in device.writes if c.endswith("PULK!")],
                         [f"#{index:03d}PULK!" for index in range(8)])

    def test_publish_replaces_old_frame_and_owns_immutable_data(self):
        leader, _ = self.make_leader()
        values = np.zeros(8)
        leader._publish(values, captured_at=90.0)
        leader._publish(values, captured_at=91.0)
        values[0] = 9.0
        sample = leader.latest()
        self.assertIsInstance(sample, teleop.LeaderSample)
        self.assertEqual((sample.sequence, sample.captured_at), (2, 91.0))
        self.assertEqual(sample.offsets[0], 0.0)
        self.assertIsNone(leader.latest())
        with self.assertRaises(FrozenInstanceError):
            sample.sequence = 10
        with self.assertRaises(ValueError):
            sample.offsets[0] = 1.0

    def test_frame_timestamp_precedes_read_completion(self):
        leader, _ = self.make_leader()
        leader.zero_angles = np.zeros(8)
        leader.calibrated.set()
        started = self.clock.now

        def read():
            self.clock.advance(0.04)
            return np.ones(8)

        leader.read_angles = read
        leader.stop_event.on_wait = leader.stop_event.set
        leader._loop()
        sample = leader.latest()
        self.assertEqual(sample.captured_at, started)
        self.assertLess(sample.captured_at, self.clock.now)
        np.testing.assert_allclose(sample.offsets, np.radians(np.ones(8)))

    def test_serial_close_cancels_and_is_idempotent(self):
        leader, device = self.make_leader()
        leader.close()
        leader.close()
        self.assertEqual(device.cancelled, ["read", "write"])
        self.assertEqual(device.close_count, 1)


class StartupAndControlTests(TeleopTestCase):
    def test_sixth_joint_direction_is_forward_on_both_arms(self):
        instance, _ = self.make_teleop()
        self.arm(instance)

        offsets = np.zeros(8)
        offsets[5] = 0.2
        left_delta = (
            instance.mappings["left"].convert_joints(offsets)
            - instance.mappings["left"].initial
        )
        right_delta = (
            instance.mappings["right"].convert_joints(offsets)
            - instance.mappings["right"].initial
        )

        self.assertAlmostEqual(left_delta[5], 0.2)
        self.assertAlmostEqual(right_delta[5], 0.2)
        np.testing.assert_allclose(np.delete(left_delta, 5), 0.0)
        np.testing.assert_allclose(np.delete(right_delta, 5), 0.0)

    def test_joint_mapping_sign_limits_and_trigger_hysteresis(self):
        mapper = teleop.ArmMapping(np.zeros(7), max_offset=0.5)
        target, edge = mapper.convert([0.2, 0.3] + [0] * 5 + [np.deg2rad(-41)])
        np.testing.assert_allclose(target[:2], [0.2, -0.3])
        self.assertTrue(edge)
        self.assertTrue(mapper.closed)
        self.assertFalse(mapper.convert([0] * 7 + [np.deg2rad(-35)])[1])
        self.assertFalse(mapper.convert([0] * 7 + [np.deg2rad(-29)])[1])
        self.assertFalse(mapper.pressed)
        self.assertTrue(mapper.convert([0] * 7 + [np.deg2rad(-41)])[1])
        self.assertFalse(mapper.closed)
        self.assertEqual(mapper.convert([2.0] + [0] * 7)[0][0], 0.5)
        hard_stop = teleop.ArmMapping(teleop.RIZON4_Q_MAX)
        self.assertEqual(hard_stop.convert([1] + [0] * 7)[0][0],
                         teleop.RIZON4_Q_MAX[0])

    def test_default_limits_and_model_velocity_cap(self):
        instance, _ = self.make_teleop()
        for values in instance.max_vel.values():
            np.testing.assert_allclose(values, [0.5] * 7)
        np.testing.assert_allclose(instance.max_acc, [1.0] * 7)
        instance, _ = self.make_teleop(max_joint_velocity=10.0)
        for values in instance.max_vel.values():
            np.testing.assert_allclose(values, teleop.RIZON4_QD_MAX)

    def test_robot_preflight_failure_never_opens_or_unlocks_serial(self):
        with patch.object(FakeRobot, "fault", return_value=True), \
                patch.object(teleop.serial, "Serial") as open_serial:
            with self.assertRaises(RuntimeError):
                teleop.DualRealTeleoperator(
                    "L", "R", "/dev/L", "/dev/R", rdk=FakeRdk, grippers=False
                )
        open_serial.assert_not_called()

    def test_start_rejects_joint_displacement_and_unreleased_trigger(self):
        for offsets in ([0.06] + [0] * 7, [0] * 7 + [np.deg2rad(-35)]):
            with self.subTest(offsets=offsets):
                instance, _ = self.make_teleop()
                with self.assertRaises(RuntimeError):
                    self.arm(instance, offsets)
                for robot in instance.robots.values():
                    self.assertFalse(self.sends(robot))
                    self.assertFalse(any(c[0] == "SwitchMode" for c in robot.calls))
                for leader in instance.leaders.values():
                    self.assertIsNone(leader.zero_angles)

    def test_init_completes_before_fresh_samples_and_live_baseline(self):
        instance, _ = self.make_teleop(init_grippers=True)
        expected = {}

        def fresh_samples():
            self.assertTrue(all(("Init",) in g.calls for g in instance.grippers.values()))
            for side, robot in instance.robots.items():
                robot.q = (np.asarray(robot.q) + 0.1).tolist()
                expected[side] = list(robot.q)
            return self.samples()

        with patch.object(instance, "_wait_for_start_samples", side_effect=fresh_samples):
            instance._arm_after_confirmation()
        for side in teleop.SIDES:
            np.testing.assert_array_equal(instance.mappings[side].initial, expected[side])
            self.assertFalse(self.sends(instance.robots[side]))

    def test_default_start_never_enables_robot_clears_fault_or_moves_gripper(self):
        instance, _ = self.make_teleop(left_tool_name="Left TCP", right_tool_name="Right TCP")
        self.arm(instance)
        for side in teleop.SIDES:
            self.assertFalse(any(c[0] in {"Enable", "ClearFault", "SendJointPosition"}
                                 for c in instance.robots[side].calls))
            self.assertFalse(any(c[0] in {"Move", "Init"} for c in instance.grippers[side].calls))
            self.assertEqual(instance.tools[side].calls,
                             [("Switch", f"{side.title()} TCP")])

    def test_gripper_setup_reuses_same_name_and_rejects_other_name_without_disable(self):
        instance, _ = self.make_teleop()
        with patch.object(
                FakeGripper, "params",
                side_effect=[
                    types.SimpleNamespace(name="Left Grav",
                        min_width=0.0, max_width=0.1, min_vel=0.01, max_vel=0.2,
                        min_force=5.0, max_force=40.0),
                    types.SimpleNamespace(name="Right Grav",
                    min_width=0.0, max_width=0.1, min_vel=0.01, max_vel=0.2,
                    min_force=5.0, max_force=40.0),
                ]):
            self.arm(instance)
        self.assertTrue(all(not any(call[0] == "Enable" for call in g.calls)
                            for g in instance.grippers.values()))

        instance, _ = self.make_teleop()
        with patch.object(
                FakeGripper, "params",
                side_effect=[types.SimpleNamespace(
                    name="Other Device", min_width=0.0, max_width=0.1,
                    min_vel=0.01, max_vel=0.2, min_force=5.0, max_force=40.0,
                )]):
            with self.assertRaisesRegex(RuntimeError, "already enabled"):
                self.arm(instance)
        self.assertFalse(any(call[0] == "Disable"
                             for call in instance.grippers["left"].calls))

    def test_gripper_params_exception_propagates(self):
        instance, _ = self.make_teleop()
        with patch.object(FakeGripper, "params", side_effect=OSError("params failed")):
            with self.assertRaisesRegex(OSError, "params failed"):
                self.arm(instance)

    def test_slow_gripper_move_refreshes_live_samples_or_times_out(self):
        for publish_new in (True, False):
            with self.subTest(publish_new=publish_new):
                instance, _ = self.ready_control(sample_timeout=0.05)
                for side in teleop.SIDES:
                    instance.leaders[side]._sequence = 1
                    original_send = instance.robots[side].SendJointPosition

                    def publish_trigger(*args, original_send=original_send, side=side):
                        original_send(*args)
                        if len(self.sends(instance.robots[side])) == 1:
                            instance.leaders[side]._publish(
                                np.array([0.0] * 7 + [np.deg2rad(-41)]),
                                captured_at=self.clock.now,
                            )

                    instance.robots[side].SendJointPosition = publish_trigger
                original_move = instance.grippers["left"].Move

                def slow_move(*args):
                    original_move(*args)
                    self.clock.advance(instance.sample_timeout + 0.01)
                    if publish_new:
                        for leader in instance.leaders.values():
                            leader._publish(np.zeros(8), captured_at=self.clock.now)

                instance.grippers["left"].Move = slow_move
                if publish_new:
                    instance.stop_event.on_wait = lambda: instance.stop_event.set()
                    self.run_until_stop(instance)
                    self.assertTrue(any(call[0] == "Move"
                                        for call in instance.grippers["left"].calls))
                else:
                    with self.assertRaisesRegex(TimeoutError, "expired"):
                        instance.run_control()

    def test_low_rate_wait_preserves_press_then_release_edge(self):
        instance, _ = self.ready_control(rate=0.1)
        for side in teleop.SIDES:
            instance.leaders[side]._sequence = 1
        phases = iter(("press", "release"))

        def publish_phase():
            phase = next(phases, "neutral")
            trigger = (np.deg2rad(-41) if phase == "press" else
                       np.deg2rad(-29) if phase == "release" else 0.0)
            for leader in instance.leaders.values():
                leader._publish(np.array([0.0] * 7 + [trigger]),
                                captured_at=self.clock.now)

        original_move = instance.grippers["left"].Move

        def stop_after_move(*args):
            original_move(*args)
            instance.stop_event.set()

        instance.grippers["left"].Move = stop_after_move

        instance.stop_event.on_wait = publish_phase
        self.run_until_stop(instance)
        self.assertTrue(any(call[0] == "Move" for call in instance.grippers["left"].calls))

    def test_run_control_alternates_gripper_targets_with_clamped_force_and_speed(self):
        instance, _ = self.ready_control()
        instance.gripper_params["left"].update(
            min_vel=0.08, max_vel=0.12, min_force=10.0, max_force=15.0
        )
        for side in teleop.SIDES:
            instance.leaders[side]._sequence = 1
        phases = iter(("press", "release", "press", "release", "stop"))

        def publish_phase():
            phase = next(phases, "stop")
            if phase == "stop":
                return
            trigger = np.deg2rad(-41 if phase == "press" else -29)
            for leader in instance.leaders.values():
                leader._publish(np.array([0.0] * 7 + [trigger]),
                                captured_at=self.clock.now)
        instance.stop_event.on_wait = publish_phase
        original_move = instance.grippers["left"].Move

        def stop_after_two_moves(*args):
            original_move(*args)
            if len([call for call in instance.grippers["left"].calls
                    if call[0] == "Move"]) == 2:
                instance.stop_event.set()

        instance.grippers["left"].Move = stop_after_two_moves
        self.run_until_stop(instance)
        moves = [call[1] for call in instance.grippers["left"].calls if call[0] == "Move"]
        self.assertEqual(moves, [(0.0, 0.08, 15.0), (0.1, 0.08, 15.0)])

    def test_q_during_enable_prevents_tool_switch_and_gripper_initialization(self):
        instance, _ = self.make_teleop(init_grippers=True)
        pending = []
        instance._poll_exit = types.MethodType(
            teleop.DualRealTeleoperator._poll_exit, instance
        )
        instance._read_terminal_lines = lambda timeout: pending[:]
        original_enable = FakeGripper.Enable

        def enable_and_receive_q(gripper, name):
            original_enable(gripper, name)
            pending.append("q")

        with patch.object(FakeGripper, "Enable", new=enable_and_receive_q):
            with self.assertRaises(teleop._StopRequested):
                self.arm(instance)
        self.assertTrue(instance.stop_event.is_set())
        self.assertEqual(instance.tools["left"].calls, [])
        self.assertFalse(any(call[0] == "Init"
                             for call in instance.grippers["left"].calls))
        self.assertNotIn("right", instance.grippers)

    def test_robot_motion_during_mode_switch_rejects_both_first_commands(self):
        for moved_side in teleop.SIDES:
            with self.subTest(moved_side=moved_side):
                instance, _ = self.make_teleop(grippers=False)
                original_switch = instance.robots["right"].SwitchMode

                def switch_and_move(mode):
                    original_switch(mode)
                    instance.robots[moved_side].q[0] += 0.2

                instance.robots["right"].SwitchMode = switch_and_move
                self.arm(instance)
                instance._arm_after_confirmation = Mock()
                with self.assertRaisesRegex(RuntimeError, "current robot position"):
                    instance.run_control()
                self.assertTrue(all(not self.sends(robot)
                                    for robot in instance.robots.values()))

    def test_first_sample_timeout_without_commands(self):
        instance, _ = self.make_teleop(first_sample_timeout=0.03)
        with self.assertRaises(TimeoutError):
            instance._wait_for_start_samples()
        self.assertTrue(all(not self.sends(r) for r in instance.robots.values()))

    def test_robot_fault_checked_even_without_first_sample(self):
        instance, _ = self.make_teleop()
        instance.robots["right"].is_fault = True
        with self.assertRaisesRegex(RuntimeError, "right"):
            instance._wait_for_start_samples()
        self.assertTrue(all(not self.sends(r) for r in instance.robots.values()))

    def test_start_discards_preconfirmation_frames(self):
        instance, _ = self.make_teleop(first_sample_timeout=0.03)
        instance._start_confirmed_at = self.clock.now
        for leader in instance.leaders.values():
            leader._publish(np.zeros(8), captured_at=self.clock.now - 0.01)
        with self.assertRaises(TimeoutError):
            instance._wait_for_start_samples()

    def test_calibration_not_committed_on_one_side_failure(self):
        instance, _ = self.make_teleop()
        left, right = instance.leaders.values()
        left.calibration_candidate = np.zeros(8)
        left.calibration_ready.set()
        instance.errors.put(("right", ValueError("bad serial frame")))
        instance.stop_event.set()
        with self.assertRaisesRegex(RuntimeError, "right UArm serial acquisition failed"):
            instance._wait_for_calibration()
        self.assertFalse(left.calibrated.is_set())
        self.assertFalse(right.calibrated.is_set())

    def test_fresh_sample_reuse_preserves_relative_targets_and_limits(self):
        instance, _ = self.ready_control(max_joint_velocity=0.4)
        values = np.array([0.02, 0.03] + [0.0] * 6)
        instance._start_samples = self.samples(values)
        count = 0

        def stop_after_three_pairs(*args):
            nonlocal count
            FakeRobot.SendJointPosition(instance.robots["right"], *args)
            count += 1
            if count == 3:
                instance.stop_event.set()

        instance.robots["right"].SendJointPosition = stop_after_three_pairs
        self.run_until_stop(instance)
        for side, robot in instance.robots.items():
            commands = self.sends(robot)
            self.assertEqual(len(commands), 3)
            target, velocity, max_velocity, max_acceleration = commands[0][1]
            expected = np.asarray(robot.q) + [0.02, -0.03, 0, 0, 0, 0, 0]
            np.testing.assert_allclose(target, expected)
            np.testing.assert_allclose(velocity, np.zeros(7))
            np.testing.assert_allclose(max_velocity, [0.4] * 7)
            np.testing.assert_allclose(max_acceleration, [1.0] * 7)
            self.assertEqual(commands[0], commands[1])

    def test_expired_sample_and_skew_prevent_both_arm_commands(self):
        for failure in ("expired", "skew"):
            with self.subTest(failure=failure):
                instance, _ = self.ready_control()
                age = 0.3 if failure == "expired" else 0.15
                sample = instance._start_samples["right"]
                instance._start_samples["right"] = teleop.LeaderSample(
                    sample.offsets, self.clock.now - age, sample.sequence
                )
                with self.assertRaises(TimeoutError):
                    instance.run_control()
                self.assertTrue(all(not self.sends(r) for r in instance.robots.values()))

    def test_joint_jump_after_valid_pair_stops_further_commands(self):
        instance, _ = self.ready_control()
        delivered = False

        def publish_jump():
            nonlocal delivered
            if not delivered:
                for leader in instance.leaders.values():
                    leader._publish(np.array([0.5] + [0.0] * 7),
                                    captured_at=self.clock.now)
                    # Initial start samples use sequence 1.
                    leader._publish(np.array([0.5] + [0.0] * 7),
                                    captured_at=self.clock.now)
                delivered = True

        instance.stop_event.on_wait = publish_jump
        with self.assertRaisesRegex(ValueError, "jump"):
            instance.run_control()
        self.assertTrue(all(len(self.sends(r)) == 1 for r in instance.robots.values()))

    def test_stop_during_left_send_prevents_right_send_and_gripper_move(self):
        instance, _ = self.ready_control()
        calls = 0
        original = instance.robots["left"].SendJointPosition

        def left_send(*args):
            nonlocal calls
            original(*args)
            calls += 1
            if calls == 2:
                instance.stop_event.set()

        instance.robots["left"].SendJointPosition = left_send

        def press_trigger():
            for leader in instance.leaders.values():
                leader._publish(np.array([0.0] * 7 + [np.deg2rad(-41)]),
                                captured_at=self.clock.now)
                leader._publish(np.array([0.0] * 7 + [np.deg2rad(-41)]),
                                captured_at=self.clock.now)

        instance.stop_event.on_wait = press_trigger
        self.run_until_stop(instance)
        self.assertEqual(len(self.sends(instance.robots["left"])), 2)
        self.assertEqual(len(self.sends(instance.robots["right"])), 1)
        self.assertTrue(all(not any(c[0] == "Move" for c in g.calls)
                            for g in instance.grippers.values()))

    def test_slow_left_send_expiring_samples_prevents_right_send(self):
        instance, _ = self.ready_control()
        original_send = instance.robots["left"].SendJointPosition

        def slow_send(*args):
            original_send(*args)
            self.clock.advance(instance.sample_timeout + 0.01)

        instance.robots["left"].SendJointPosition = slow_send
        with self.assertRaisesRegex(TimeoutError, "expired"):
            instance.run_control()
        self.assertEqual(len(self.sends(instance.robots["left"])), 1)
        self.assertFalse(self.sends(instance.robots["right"]))

    def test_low_dispatch_rate_still_polls_q_during_period_wait(self):
        instance, _ = self.ready_control(rate=0.1)
        pending = []
        instance._poll_exit = types.MethodType(
            teleop.DualRealTeleoperator._poll_exit, instance
        )
        instance._read_terminal_lines = lambda timeout: pending[:]
        instance.stop_event.on_wait = lambda: pending.append("q")
        started = self.clock.now
        self.run_until_stop(instance)
        self.assertLessEqual(self.clock.now - started, 0.021)
        self.assertTrue(all(len(self.sends(robot)) == 1
                            for robot in instance.robots.values()))

    def test_low_dispatch_rate_detects_expiry_before_next_dispatch(self):
        instance, _ = self.ready_control(rate=0.1, sample_timeout=0.05)
        started = self.clock.now
        with self.assertRaisesRegex(TimeoutError, "expired"):
            instance.run_control()
        self.assertLess(self.clock.now - started, 0.1)
        self.assertTrue(all(len(self.sends(robot)) == 1
                            for robot in instance.robots.values()))

    def test_running_q_and_eof_stop_before_any_command(self):
        for line in ("q\n", "quit\n", ""):
            with self.subTest(line=line):
                instance, _ = self.ready_control()
                instance._poll_exit = types.MethodType(
                    teleop.DualRealTeleoperator._poll_exit, instance
                )
                with patch.object(teleop.sys, "stdin", io.StringIO(line)), \
                        patch.object(teleop.select, "select", return_value=([object()], [], [])):
                    self.run_until_stop(instance)
                self.assertTrue(instance.stop_event.is_set())
                self.assertTrue(all(not self.sends(r) for r in instance.robots.values()))

    def test_close_stops_both_robots_before_grippers_and_is_idempotent(self):
        instance, devices = self.make_teleop()
        self.arm(instance)
        order = []
        for side in teleop.SIDES:
            instance.robots[side].Stop = Mock(
                side_effect=lambda side=side: order.append(("robot", side))
            )
            instance.grippers[side].Stop = Mock(
                side_effect=lambda side=side: order.append(("gripper", side))
            )
            instance.commanded_grippers.add(side)
        instance.close()
        instance.close()
        self.assertEqual(order, [("robot", "left"), ("robot", "right"),
                                 ("gripper", "left"), ("gripper", "right")])
        self.assertTrue(all(d.close_count == 1 for d in devices))

    def test_close_attempts_both_stops_despite_mode_and_stop_failures(self):
        instance, devices = self.make_teleop()
        self.arm(instance)
        left, right = instance.robots.values()
        left.mode = Mock(side_effect=RuntimeError("mode unavailable"))
        left.Stop = Mock(side_effect=RuntimeError("left Stop failed"))
        right.Stop = Mock()
        instance.close()
        left.Stop.assert_called_once()
        right.Stop.assert_called_once()
        self.assertTrue(all(d.closed for d in devices))

    def test_partial_mode_switch_failure_still_stops_changed_robot(self):
        instance, devices = self.make_teleop()
        left, right = instance.robots.values()

        def switch_then_fail(mode):
            right.current_mode = mode
            raise RuntimeError("mode changed but acknowledgement failed")

        right.SwitchMode = switch_then_fail
        with self.assertRaisesRegex(RuntimeError, "acknowledgement"):
            self.arm(instance)
        instance.close()
        self.assertIn(("Stop",), left.calls)
        self.assertIn(("Stop",), right.calls)
        self.assertTrue(all(d.closed for d in devices))


class CliAndStdinTests(TeleopTestCase):
    BASE_ARGS = ["--left-robot-sn", "L", "--right-robot-sn", "R", "--no-grippers"]

    def test_cli_separates_sampling_and_dispatch_options(self):
        args = teleop.parse_args(self.BASE_ARGS + [
            "--rate", "25", "--leader-rate", "60", "--serial-timeout", "0.04",
            "--sample-timeout", "0.3", "--first-sample-timeout", "3",
            "--max-sample-skew", "0.12", "--start-tolerance", "0.06",
            "--max-joint-step", "0.2",
        ])
        self.assertEqual((args.rate, args.leader_rate), (25.0, 60.0))
        self.assertEqual((args.serial_timeout, args.sample_timeout), (0.04, 0.3))
        self.assertEqual(args.first_sample_timeout, 3.0)
        self.assertEqual((args.max_sample_skew, args.start_tolerance, args.max_joint_step),
                         (0.12, 0.06, 0.2))

    def test_cli_rejects_invalid_numeric_options(self):
        options = ("rate", "leader-rate", "serial-timeout", "sample-timeout",
                   "first-sample-timeout", "max-sample-skew", "start-tolerance",
                   "max-joint-step", "max-joint-offset", "max-joint-velocity",
                   "max-joint-acceleration")
        with patch.object(teleop.sys, "stderr", io.StringIO()):
            for option in options:
                for value in ("0", "-1", "nan", "inf"):
                    with self.subTest(option=option, value=value), \
                            self.assertRaises(SystemExit):
                        teleop.parse_args(self.BASE_ARGS + [f"--{option}", value])
            for option in ("rate", "leader-rate"):
                for value in ("0.09", "100.1"):
                    with self.subTest(option=option, value=value), \
                            self.assertRaises(SystemExit):
                        teleop.parse_args(self.BASE_ARGS + [f"--{option}", value])

    def test_cli_requires_device_names_and_rejects_conflicting_gripper_flags(self):
        with patch.object(teleop.sys, "stderr", io.StringIO()):
            for argv in ([], self.BASE_ARGS[:-1], self.BASE_ARGS + ["--init-grippers"]):
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    teleop.parse_args(argv)
        args = teleop.parse_args(self.BASE_ARGS[:-1] + [
            "--left-gripper-name", "Left Grav", "--right-gripper-name", "Right Grav",
        ])
        self.assertFalse(args.no_grippers)

    def test_cli_rejects_blank_devices_duplicate_serials_and_impossible_sample_period(self):
        cases = (
            self.BASE_ARGS + ["--left-robot-sn", "  "],
            ["--left-robot-sn", "L", "--right-robot-sn", " R ",
             "--no-grippers", "--left-port", " ", "--right-port", "/dev/R"],
            ["--left-robot-sn", " L ", "--right-robot-sn", "L",
             "--no-grippers"],
            self.BASE_ARGS + ["--leader-rate", "50", "--sample-timeout", "0.02"],
        )
        with patch.object(teleop.sys, "stderr", io.StringIO()):
            for argv in cases:
                with self.subTest(argv=argv), self.assertRaises(SystemExit):
                    teleop.parse_args(argv)

    def test_constructor_rejects_blank_devices_duplicate_serials_and_sample_period(self):
        invalid = (
            (" ", "R", "/dev/L", "/dev/R", {}),
            ("L", "R", " ", "/dev/R", {}),
            (" L ", "L", "/dev/L", "/dev/R", {}),
            ("L", "R", "/dev/L", "/dev/R",
             {"leader_rate": 50.0, "sample_timeout": 0.02}),
        )
        with patch.object(teleop.serial, "Serial") as open_serial:
            for left, right, left_port, right_port, options in invalid:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    teleop.DualRealTeleoperator(
                        left, right, left_port, right_port, rdk=FakeRdk,
                        grippers=False, **options,
                    )
        open_serial.assert_not_called()

    def test_main_returns_status_and_restores_signal_handlers(self):
        args = teleop.parse_args(self.BASE_ARGS)
        for run_error, expected in ((None, 0), (RuntimeError("run failed"), 1)):
            previous = {teleop.signal.SIGINT: object(), teleop.signal.SIGTERM: object()}
            installed = {}

            def signal_mock(signum, handler):
                old = installed.get(signum, previous[signum])
                installed[signum] = handler
                return old

            instance = Mock()
            instance.run.side_effect = run_error
            with patch.object(teleop, "parse_args", return_value=args), \
                    patch.object(teleop, "DualRealTeleoperator", return_value=instance), \
                    patch.object(teleop.signal, "signal", side_effect=signal_mock) as set_signal, \
                    patch.object(teleop.sys, "stderr", io.StringIO()):
                self.assertEqual(teleop.main([]), expected)
            self.assertEqual(instance.close.call_count, 1)
            self.assertEqual(set_signal.call_count, 4)
            self.assertIs(set_signal.call_args_list[-2].args[1], previous[teleop.signal.SIGINT])
            self.assertIs(set_signal.call_args_list[-1].args[1], previous[teleop.signal.SIGTERM])

    def test_rdk_version_gate_rejects_other_api_versions(self):
        for version in ("2.0.0", "1.9.4"):
            with self.subTest(version=version), \
                    patch.object(teleop, "distribution_version", return_value=version), \
                    self.assertRaises(RuntimeError):
                teleop.load_flexiv_rdk()

    def test_real_pipe_eof_requests_stop_without_isatty_assumption(self):
        instance, _ = self.make_teleop()
        read_fd, write_fd = os.pipe()
        os.close(write_fd)
        with os.fdopen(read_fd, "r") as reader, patch.object(teleop.sys, "stdin", reader):
            self.assertTrue(teleop.DualRealTeleoperator._poll_exit(instance))
        self.assertTrue(instance.stop_event.is_set())

    def test_real_pipe_half_line_does_not_block_and_quit_is_recognized(self):
        instance, _ = self.make_teleop()
        read_fd, write_fd = os.pipe()
        try:
            with os.fdopen(read_fd, "r") as reader, patch.object(teleop.sys, "stdin", reader):
                os.write(write_fd, b"q")
                self.assertFalse(teleop.DualRealTeleoperator._poll_exit(instance))
                os.write(write_fd, b"uit\n")
                self.assertTrue(teleop.DualRealTeleoperator._poll_exit(instance))
        finally:
            os.close(write_fd)


if __name__ == "__main__":
    unittest.main()
