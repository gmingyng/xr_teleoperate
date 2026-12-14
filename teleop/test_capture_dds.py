"""Run the real capture control loop against in-memory DDS endpoints."""
import time
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from teleop import teleop_dagger as app
from teleop.robot_control import robot_arm as arm
from unitree_openpi.robot_ctrl.dds import ARM_SLOTS, GRIP_SLOTS
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_


class CaptureDDSTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.init = self.stack.enter_context(patch("unitree_sdk2py.core.channel.ChannelFactoryInitialize"))
        self.pub = self.stack.enter_context(patch.object(arm, "ChannelPublisher"))
        self.sub = self.stack.enter_context(patch.object(arm, "ChannelSubscriber"))
        self.sample = unitree_hg_msg_dds__LowState_()
        for i in GRIP_SLOTS:
            self.sample.motor_state[i].q = 1.
        self.sub.return_value.Read.return_value = self.sample
        self.sent = []
        self.pub.return_value.Write.side_effect = self.write
        cfg = app.load_config(app.ROOT/"unitree_openpi/config/g1d.json")
        self.backend = app.capture_backend(cfg)
        self.assertEqual(cfg["motion"]["gripper_speed"], 1.)
        self.ik = app.prepare_arm_ik()
        kin = app.CaptureKinematics(cfg, self.ik)
        self.ctrl = app.EEFController(cfg, self.backend, kin, execute=True, control_waist=False)
        self.stack.callback(self.ctrl.close)
        self.ctrl.connect()
        self.wait(lambda: len(self.sent) >= 2)

    def write(self, msg):
        self.sent.append(np.array([m.q for m in msg.motor_cmd]))
        return True

    def wait(self, ready):
        deadline = time.monotonic() + 2
        while not ready():
            if time.monotonic() > deadline:
                self.fail(str(self.backend.health()))
            time.sleep(.005)

    def test_single_publisher_and_freeze(self):
        self.init.assert_called_once()
        self.pub.assert_called_once()
        self.sub.assert_called_once()
        ctrl = self.backend.arm
        self.assertIsInstance(ctrl, arm.G1_29_Arm_Internal_Dex1_Controller)
        self.assertIs(ctrl.publish_thread, self.backend._thread)
        active = {i for i, m in enumerate(ctrl.msg.motor_cmd) if m.mode}
        self.assertEqual(active, set(ARM_SLOTS + GRIP_SLOTS))
        self.assertEqual(ctrl.gripper_kp, 3.5)
        self.assertEqual(ctrl.gripper_step_rad, .75)
        self.assertAlmostEqual(self.sent[0][31], 1.)
        q = np.zeros(14)
        q[0] = .08
        self.ctrl.apply(None, time.monotonic()+1, joint_positions=q,
                        gripper_positions=[2., 0.], wait_for_arrival=False)
        self.wait(lambda: self.sent[-1][15] > 0 and self.sent[-1][31] > 1.)
        self.ctrl.freeze()
        n = len(self.sent)
        self.wait(lambda: len(self.sent) > n + 3)
        np.testing.assert_array_equal(self.sent[n-1], self.sent[-1])
        arr = np.array(self.sent)
        self.assertLessEqual(np.abs(np.diff(arr[:, 15])).max(), .02001)
        np.testing.assert_allclose(np.max(np.abs(np.diff(arr[:, [31, 33]], axis=0)), axis=0), .032, atol=1e-6)
        with self.assertRaises(TimeoutError):
            self.ctrl.apply(None, 0, joint_positions=q)
        self.ctrl.close()
        self.assertFalse(ctrl.publish_thread.is_alive())
        self.assertFalse(ctrl.subscribe_thread.is_alive())
        self.pub.return_value.Close.assert_called_once()
        self.sub.return_value.Close.assert_called_once()

    def test_mode_change_latches_fault(self):
        self.sample.mode_machine += 1
        self.wait(lambda: self.backend.health()["fault"])
        with self.assertRaises(RuntimeError):
            self.backend.command(np.zeros(14), np.zeros(14))

    def test_stale_feedback(self):
        self.sub.return_value.Read.return_value = None
        self.wait(lambda: self.backend.health()["fault"])
        with self.assertRaises(RuntimeError):
            self.backend.read()

    def test_failed_write(self):
        self.pub.return_value.Write.side_effect = lambda msg: False
        self.wait(lambda: self.backend.health()["fault"])
        with self.assertRaises(RuntimeError):
            self.backend.read()


    def test_watchdog_stops_pending_motion(self):
        with self.backend._lock:
            before = self.sent[-1].copy()
            self.backend.command(np.full(14, .08), np.zeros(14), np.zeros(2))
            self.backend._last_command -= self.backend.motion["action_timeout_s"] + .1
            count = len(self.sent)
        self.wait(lambda: len(self.sent) >= count + 3)
        np.testing.assert_array_equal(before, self.sent[-1])

    def test_default_recorder_loop(self):
        self.ctrl.close()
        self.sent.clear()
        original = arm.G1_29_Arm_Internal_Dex1_Controller(
            gripper_target=lambda state, previous: np.array([3., 0.]),
            gripper_kp=3., gripper_step_rad=.25)
        try:
            self.wait(lambda: len(self.sent) >= 2)
            self.assertEqual(original.msg.motor_cmd[12].mode, 1)
            original.ctrl_dual_arm(np.full(14, .03), np.zeros(14))
            self.wait(lambda: self.sent[-1][15] > .02)
            np.testing.assert_allclose(self.sent[-1][15:29], .03)
            np.testing.assert_allclose(self.sent[-1][[31, 33]], [1.25, .75])
        finally:
            original.close()

    def test_grip_contact_does_not_latch_tracking_fault(self):
        backend = self.backend
        self.assertIsNone(backend.motion["gripper_tracking_tolerance"])
        backend.command(np.zeros(14), np.zeros(14), np.array([5.4, 0.]))
        self.wait(lambda: self.sent[-1][31] > 1.5)
        time.sleep(backend.motion["tracking_window_s"] + .05)
        self.assertIsNone(backend.health()["fault"])
        backend.read()

    def test_startup_opens_both_grippers_through_arm_reset(self):
        app.open_grippers_for_startup(self.ctrl, np.array([[0., 0.], [5.4, 5.4]]))
        self.backend.command(np.zeros(14), np.zeros(14))
        self.wait(lambda: np.all(self.sent[-1][[31, 33]] > 1.03))
        np.testing.assert_allclose(self.backend._grip_target, [5.4, 5.4])

    def test_recorder_shared_dex1(self):
        from unitree_openpi.robot_ctrl.dex1 import Dex1Limiter
        self.ctrl.close()
        self.sent.clear()
        cfg = app.load_config(app.ROOT/"unitree_openpi/config/g1d.json")
        recorder = arm.G1_29_Arm_Internal_Dex1_Controller(
            gripper_target=lambda state, previous: np.array([5.4, 0.]),
            dex1=Dex1Limiter(cfg))
        try:
            self.wait(lambda: len(self.sent) >= 28)
            samples = np.asarray(self.sent)[:, [31, 33]]
            np.testing.assert_allclose(samples[0], [1.032, .968], atol=1e-6)
            np.testing.assert_allclose(samples[-1], [1.75, .25], atol=1e-6)
        finally:
            recorder.close()
