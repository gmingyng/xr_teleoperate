"""Hardware-free rollout regression tests. Run python -m unittest teleop.test_dagger."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from teleop import teleop_dagger as app


class RolloutTest(unittest.TestCase):
    def simulate(self, execute, fmt="lerobot_v3", rtc=False, busy=False):
        events = []
        keys = iter(["", "yb", "", "", "", "y", "yb", "b", "", "y", "", "b", "", "x", "",
                     "a", "", "", "yb", "", "", "", "yb", "", "ax", "", "", "", "yb", "", "!"])
        image = np.zeros((4, 4, 3), np.uint8)

        def xr():
            key = next(keys, None)
            if key is None:
                raise KeyboardInterrupt
            return SimpleNamespace(
                motion_data_ready=key != "!", motion_data_timestamp=time.monotonic(),
                left_ctrl_aButton="x" in key, left_ctrl_bButton="y" in key,
                right_ctrl_aButton="a" in key, right_ctrl_bButton="b" in key,
                left_ctrl_squeeze=False, right_ctrl_squeeze=False,
                left_wrist_pose=np.eye(4), right_wrist_pose=np.eye(4),
                left_ctrl_trigger=False, right_ctrl_trigger=False, left_ctrl_triggerValue=10., right_ctrl_triggerValue=10.)

        def record(*args, **kw):
            op = kw["operator"]
            self.assertEqual(kw["actions"]["left_ee"]["qpos"], [.25])
            self.assertEqual(kw["actions"]["right_ee"]["qpos"], [.5])
            events.append((op["action_source_id"], op["left_clutch"], op["right_clutch"]))

        with ExitStack() as stack:
            def mock(path):
                return stack.enter_context(patch(path))
            prompts = mock("teleop.teleop_dagger.RecordingVoice")
            prompts.return_value.writer_hooks.return_value = {"on_episode_started": prompts.return_value.started}
            capture = mock("teleop.teleop_dagger.CaptureBackend")
            capture.return_value.published_grip.return_value = np.array([.25, .5])
            mock("teleop.teleop_dagger.CaptureKinematics")
            ctrl = mock("teleop.teleop_dagger.EEFController").return_value
            for name in ("G1DDSBackend", "G1DKinematics", "ControllerLease", "PolicyClient"):
                mock("teleop.teleop_dagger." + name)
            mock("teleop.teleop_dagger.move_to_reset").side_effect = lambda *a: events.append("reset")
            mock("teleop.televuer.tv_wrapper.TeleVuerWrapper").return_value.get_tele_data.side_effect = xr
            cam = mock("teleop.teleop_dagger.CameraCapture").return_value
            cam.snapshot.side_effect = lambda: {
                k: dict(image=image, bgr=image, received_monotonic_s=time.monotonic())
                for k in ("head", "left_wrist", "right_wrist")}
            ctrl.snapshot.side_effect = lambda: (
                dict(q14=np.zeros(14), grip_q2=np.ones(2), received_monotonic_s=time.monotonic()),
                dict(left=np.eye(4), right=np.eye(4)))
            ctrl.kin.solve.return_value = np.zeros(14)
            ctrl.apply.side_effect = lambda *a, **kw: events.append("apply")
            predict = mock("teleop.teleop_dagger.predict")
            predict.return_value = np.ones((5, 16))
            for path in ("teleop.utils.v3_writer.V3Writer", "teleop.utils.episode_writer.EpisodeWriter"):
                factory = mock(path)
                if ("v3_writer" in path) == (fmt == "lerobot_v3"):
                    selected = factory
                writer = factory.return_value
                writer.is_saving.return_value = busy
                writer.create_episode.side_effect = lambda **kw: events.append("start") or True
                writer.add_item.side_effect = record
                writer.save_episode.side_effect = lambda: events.append("save")
                writer.discard_episode.side_effect = lambda: events.append("discard")
                writer.close.side_effect = lambda: events.append("close")
            args = SimpleNamespace(url="ws://unused", prompt="test", task_desc=None, task_steps=None, hz=30, execute=execute,
                                   barcode_scanner=False, record_format=fmt, max_execute=3, warmup_timeout_s=120, rtc=rtc, rtc_prefix_len=2,
                                   task_dir=Path("mock_rollout"))
            with self.assertRaises(KeyboardInterrupt):
                app.run(args)
            self.assertEqual(ctrl.backend.command.call_count, int(execute))
            if execute:
                prompts.return_value.writer_hooks.assert_called_once_with(include_saving=fmt == "lerobot_v3")
                self.assertIs(selected.call_args.kwargs["on_episode_started"], prompts.return_value.started)
                prompts.return_value.close.assert_called_once()
                if busy:
                    prompts.return_value.saving.assert_called()
            else:
                prompts.assert_not_called()
                capture.assert_not_called()
            self.assertGreater(predict.call_count, 2)
            if rtc:
                requests = [c.args[1] for c in predict.call_args_list]
                guided = [o for o in requests if "rtc_prefix" in o]
                self.assertTrue(guided)
                for obs in guided:
                    self.assertEqual(obs["rtc_prefix"].shape, (2, 16))
                    self.assertTrue(1 <= obs["rtc_delay"] <= 2)
                self.assertNotIn("rtc_prefix", requests[0])
        return events

    def test_ttrtc(self):
        events = self.simulate(True, rtc=True)
        self.assertEqual(events.count("start"), 3)
        self.assertEqual(events.count("reset"), 3)

    def test_warmup(self):
        client = MagicMock()
        client.metadata = {"g1d":dict(rtc=True, rtc_mode="ttrtc", action_horizon=25)}
        client.infer.return_value = {"actions":np.zeros((25,16))}
        obs = {"_unitree":{"sequence":1}, "observation/state":np.zeros(16)}
        self.assertIsNone(app.warmup_policy(client, obs, True, 8, 120))
        first, second = client.infer.call_args_list
        self.assertNotIn("rtc_prefix", first.args[0])
        self.assertEqual(second.args[0]["rtc_prefix"].shape, (8,16))
        self.assertEqual(second.args[0]["_unitree"]["sequence"], 2)
        self.assertEqual(first.kwargs, second.kwargs)
        self.assertEqual(first.kwargs, {"timeout_s":120})
        client.infer.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            app.predict(client, obs, 16, True)
        self.assertEqual(client.infer.call_args.kwargs, {})
        client.close.assert_called_once()

    def test_ttrtc_handshake(self):
        client = MagicMock()
        spec = dict(rtc=True, rtc_mode="ttrtc", action_horizon=25)
        client.metadata = {"g1d":spec}
        client.infer.return_value = {"actions":np.zeros((25,16))}
        obs = {"_unitree":{"sequence":1}}
        self.assertEqual(app.predict(client, obs, 16, True).shape, (25,16))
        spec["rtc_mode"] = "vjp"
        with self.assertRaises(ValueError):
            app.predict(client, obs, 16, True)

    def test_rollout(self):
        for fmt in ("lerobot_v3", "raw"):
            events = self.simulate(True, fmt)
            self.assertEqual(events[:2], ["reset", "start"])
            self.assertEqual(events.count("reset"), 3)
            self.assertEqual(events.count("start"), 3)
            self.assertEqual(events.count("discard"), 1)
            if fmt == "lerobot_v3":
                self.assertEqual(events.count("save"), 2)
            else:
                self.assertEqual(events.count("close"), 3)
            frames = [e for e in events if isinstance(e, tuple)]
            self.assertEqual(len(frames), 16)
            self.assertEqual(frames[0], (0, False, False))
            self.assertEqual(frames[4:10:2], [(2, True, False), (2, True, True), (2, False, True)])
            self.assertEqual(frames[10], (0, False, False))
            self.assertEqual(frames[11], (1, False, False))

    def test_no_execution_while_previous_save_pending(self):
        events = self.simulate(True, busy=True)
        self.assertNotIn("start", events)
        self.assertNotIn("apply", events)

    def test_dry(self):
        events = self.simulate(False)
        self.assertNotIn("reset", events)
        self.assertNotIn("start", events)



class TakeoverTest(unittest.TestCase):
    def test_bad_pose(self):
        for bad in [np.diag([-1., 1., 1., 1.]), np.zeros((4, 4)), np.full((4, 4), np.nan),
                    np.diag([1., 1.2, 1., 1.])]:
            with self.assertRaises(ValueError):
                app.wrist_pose(bad)

    def test_right_takeover_real_ik(self):
        from scipy.spatial.transform import Rotation
        kin = app.prepare_arm_ik()
        q = np.zeros(14)
        hand = np.eye(4)
        hand[:3, :3] = Rotation.from_rotvec([1.1, -.8, 2.1]).as_matrix().astype(np.float32)
        xr = SimpleNamespace(right_wrist_pose=hand, right_ctrl_trigger=True)
        arb = app.ActionArbiter()
        state = dict(q14=q, grip_q2=np.ones(2))
        limits = np.array([[0., 0.], [5., 5.]])
        self.assertTrue(arb.transition((False, True), state))
        row = arb.correction(xr, state, kin, limits)
        np.testing.assert_allclose(row[:15], app.joint_state_vector(state)[:15], atol=1e-6)
        self.assertEqual(row[15], 0.)
        hand[0, 3] += .005
        row = arb.correction(xr, state, kin, limits)
        np.testing.assert_array_equal(row[:7], q[:7])
        end = kin.solve_fk(np.r_[row[:7], row[8:15]])[1]
        delta = end[0] - kin.solve_fk(q)[1][0]
        self.assertGreater(delta, 0)
        self.assertLessEqual(delta, .006)
        xr.right_ctrl_trigger = False
        self.assertEqual(arb.correction(xr, state, kin, limits)[15], limits[1, 1])
        ref = arb.references[1]
        arb.transition((True, True), state)
        self.assertIs(arb.references[1], ref)

    def test_raw_camera_order(self):
        imgs = [np.full((8, 10, 3), j, np.uint8) for j in range(4)]
        frames = {"head": {"bgr": np.hstack(imgs[:2])},
                  "left": {"bgr": imgs[2]}, "right": {"bgr": imgs[3]}}
        for j, img in enumerate(app.recording_colors(frames, "left", "right").values()):
            np.testing.assert_array_equal(img, imgs[j])

    def test_solver_failure_holds(self):
        with patch.object(app.ActionArbiter, "correction", side_effect=ValueError("invalid IK")):
            events = RolloutTest().simulate(True, rtc=True)
        frames = [e for e in events if isinstance(e, tuple)]
        self.assertTrue(any(left or right for _, left, right in frames))
        self.assertTrue(all(src == 0 for src, left, right in frames if left or right))
        self.assertIn((1, False, False), frames[10:])

    def test_verified_and_legacy_wrist_mapping(self):
        from data_processing.convert_raw_to_lerobot_v3 import camera_mapping
        info = {"camera_mapping": app.CAMERAS}
        self.assertEqual(camera_mapping(info)["color_2"], "cam_right_wrist")
        self.assertEqual(camera_mapping(dict(info, camera_mapping_verified=True)), app.CAMERAS)

    def test_left_trigger_from_closed(self):
        arb = app.ActionArbiter()
        state = dict(q14=np.zeros(14), grip_q2=np.array([.103, .7]))
        limits = np.array([[0., 0.], [5.4, 5.4]])
        xr = SimpleNamespace(left_wrist_pose=np.eye(4), left_ctrl_squeeze=True)
        kin = app.prepare_arm_ik()
        for pressed, target in [(False, 5.4), (True, 0.), (False, 5.4), (False, 5.4)]:
            xr.left_ctrl_trigger = pressed
            arb.transition((True, False), state)
            row = arb.correction(xr, state, kin, limits)
            np.testing.assert_allclose(row[[7,15]], [target,.7])
            arb.reanchor = not pressed
