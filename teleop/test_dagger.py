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
    def simulate(self, execute, fmt="lerobot_v3", rtc=False):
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
                left_ctrl_triggerValue=10., right_ctrl_triggerValue=10.)

        def record(*args, **kw):
            op = kw["operator"]
            events.append((op["action_source_id"], op["left_clutch"], op["right_clutch"]))

        with ExitStack() as stack:
            def mock(path):
                return stack.enter_context(patch(path))
            ctrl = mock("teleop.teleop_dagger.EEFController").return_value
            for name in ("G1DDSBackend", "G1DKinematics", "ControllerLease", "PolicyClient"):
                mock("teleop.teleop_dagger." + name)
            mock("teleop.teleop_dagger.move_to_reset").side_effect = lambda *a: events.append("reset")
            mock("teleop.televuer.tv_wrapper.TeleVuerWrapper").return_value.get_tele_data.side_effect = xr
            cam = mock("teleop.teleop_dagger.CameraCapture").return_value
            cam.snapshot.side_effect = lambda: {
                k: dict(image=image, head_views={"right": image}, received_monotonic_s=time.monotonic())
                for k in ("head", "left_wrist", "right_wrist")}
            ctrl.snapshot.side_effect = lambda: (
                dict(q14=np.zeros(14), grip_q2=np.ones(2), received_monotonic_s=time.monotonic()),
                dict(left=np.eye(4), right=np.eye(4)))
            ctrl.kin.solve.return_value = np.zeros(14)
            ctrl.apply.side_effect = lambda *a, **kw: events.append("apply")
            predict = mock("teleop.teleop_dagger.predict")
            predict.return_value = np.ones((5, 16))
            for path in ("teleop.utils.v3_writer.V3Writer", "teleop.utils.episode_writer.EpisodeWriter"):
                writer = mock(path).return_value
                writer.create_episode.side_effect = lambda **kw: events.append("start") or True
                writer.add_item.side_effect = record
                writer.save_episode.side_effect = lambda: events.append("save")
                writer.discard_episode.side_effect = lambda: events.append("discard")
                writer.close.side_effect = lambda: events.append("close")
            args = SimpleNamespace(url="ws://unused", prompt="test", hz=60, execute=execute,
                                   barcode_scanner=False, record_format=fmt, max_execute=3, warmup_timeout_s=120, rtc=rtc, rtc_prefix_len=2,
                                   task_dir=Path("mock_rollout"))
            with self.assertRaises(KeyboardInterrupt):
                app.run(args)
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

    def test_dry(self):
        events = self.simulate(False)
        self.assertNotIn("reset", events)
        self.assertNotIn("start", events)

