"""Interactive G1-D DAgger: record complete policy and human rollouts."""
import argparse
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import time

import numpy as np

from teleop.utils.controller_controls import ControllerButtons, ControllerControlMapper
from teleop.utils.output_gate import motion_input_is_live
from teleop.utils.barcode import BarcodeReceiver
from unitree_openpi.policy_protocol import joint_state_vector, parse_joint_actions
from unitree_openpi.robot_ctrl.controller import EEFController
from unitree_openpi.robot_ctrl.dds import G1DDSBackend
from unitree_openpi.robot_ctrl.kinematics import G1DKinematics
from unitree_openpi.robot_ctrl.joint_motion import joint_limits
from unitree_openpi.scripts.reset_dual_arms import move_to_reset
from unitree_openpi.utils.cameras import CameraCapture
from unitree_openpi.utils.config import load_config
from unitree_openpi.utils.ownership import ControllerLease
from unitree_openpi.utils.websocket import PolicyClient

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ID = {"hold": 0, "policy": 1, "human": 2}
SIDES = ("left", "right")
CAMERAS = dict(zip(("color_0","color_1","color_2","color_3"),
                   ("cam_left_high","cam_right_high","cam_left_wrist","cam_right_wrist")))


class ActionArbiter:
    def __init__(self):
        self.held = (False, False)
        self.epoch = 0
        self.chunk = deque()
        self.reference = {}

    def invalidate(self):
        self.epoch += 1
        self.chunk.clear()

    def transition(self, held, xr, state, poses):
        if held == self.held:
            return False
        self.invalidate()
        self.held = held
        self.reference.clear()
        self.hold_q = state["q14"].copy()
        self.hold_g = state["grip_q2"].copy()
        for i, side in enumerate(SIDES):
            if held[i]:
                self.reference[side] = (getattr(xr, side+"_wrist_pose").copy(), poses[side].copy(),
                                        getattr(xr, side+"_ctrl_triggerValue"))
        return True

    def correction(self, xr, seed, kin, limits, first):
        # A mode edge commands exactly the measured joint angles (no IK branch change).
        q = self.hold_q.copy()
        g = self.hold_g.copy()
        if not first:
            targets = {}
            for i, side in enumerate(SIDES):
                if not self.held[i]:
                    continue
                hand0, tool0, trigger0 = self.reference[side]
                hand = getattr(xr, side+"_wrist_pose")
                target = tool0.copy()
                target[:3, 3] += hand[:3, 3] - hand0[:3, 3]
                target[:3, :3] = hand[:3, :3] @ hand0[:3, :3].T @ tool0[:3, :3]
                targets[side] = target
                delta = getattr(xr, side+"_ctrl_triggerValue") - trigger0
                g[i] += delta * (limits[1,i] - limits[0,i]) / 10
            solved = kin.solve(targets, seed)
            for i, held in enumerate(self.held):
                if held:
                    q[7*i:7*i+7] = solved[7*i:7*i+7]
        g = np.clip(g, *limits)
        return np.r_[q[:7], g[0], q[7:], g[1]]


def parts(row):
    return {k: {"qpos": row[s].tolist()} for k,s in
            (("left_arm",slice(0,7)), ("left_ee",slice(7,8)),
             ("right_arm",slice(8,15)), ("right_ee",slice(15,16)))}


def predict(client, obs, state_dim, rtc=False, *, warmup_timeout=None):
    if client.connection is None:
        spec = client.connect()["g1d"]
        if (spec["action_space"], spec["action_representation"], spec["state_dim"],
            spec["action_dim"], spec.get("gripper_units")) != ("joint","absolute",state_dim,16,"motor_position"):
            raise ValueError("Incompatible G1-D joint policy")
    if rtc:
        spec = client.metadata["g1d"]
        if not spec.get("rtc") or spec.get("rtc_mode") != "ttrtc":
            raise ValueError("Expected rtc_mode=ttrtc. Check the training config and server --rtc")
        horizon = spec.get("action_horizon")
        if type(horizon) is not int or not 2 <= horizon <= 64:
            raise ValueError("Invalid RTC action horizon")
    try:
        if warmup_timeout is None:
            response = client.infer(obs)
        else:
            response = client.infer(obs, timeout_s=warmup_timeout)
    except TimeoutError:
        # A late response must never be consumed by the next request.
        client.close()
        raise
    if response.get("observation_id", obs["_unitree"]["sequence"]) != obs["_unitree"]["sequence"]:
        raise ValueError("Mismatched observation_id")
    if rtc:
        chunk = parse_joint_actions(response, max_steps=horizon, dtype=np.float32)
        if len(chunk) != horizon:
            raise ValueError("Incomplete RTC response")
        return chunk
    return parse_joint_actions(response)


def warmup_policy(client, obs, rtc, prefix_len, timeout):
    """Exercise both samplers off the control path. Never return executable actions."""
    dim = len(obs["observation/state"])
    started = time.monotonic()
    actions = predict(client, obs, dim, rtc, warmup_timeout=timeout)
    print(f"Policy warmup: {time.monotonic()-started:.2f}s", flush=True)
    if rtc:
        prefix = actions[:prefix_len].copy()
        meta = dict(obs["_unitree"], sequence=obs["_unitree"]["sequence"] + 1)
        guided = dict(obs, _unitree=meta, rtc_prefix=prefix, rtc_delay=1)
        started = time.monotonic()
        predict(client, guided, dim, True, warmup_timeout=timeout)
        print(f"TTRTC prefix warmup: {time.monotonic()-started:.2f}s", flush=True)


def run(args):
    from teleop.televuer.tv_wrapper import TeleVuerWrapper
    from teleop.utils.episode_writer import EpisodeWriter
    cfg = load_config(ROOT/"unitree_openpi/config/g1d.json")
    cfg["policy"].update(url=args.url, action_space="joint")
    period = 1 / args.hz
    limits = np.asarray(cfg["policy"]["gripper_command_limits"])
    stream_by_key = {value:key for key,value in cfg["policy"]["image_keys"].items()}
    left_stream = stream_by_key["observation/images/left_wrist"]
    right_stream = stream_by_key["observation/images/right_wrist"]
    arb = ActionArbiter()
    with ExitStack() as stack:
        if args.execute:
            stack.enter_context(ControllerLease(cfg["device"]["controller_lock"]))
        ctrl = EEFController(cfg,G1DDSBackend(cfg),G1DKinematics(cfg),execute=args.execute,control_waist=False)
        stack.callback(ctrl.close)
        ctrl.connect()
        cam = CameraCapture(cfg["cameras"], head_views=("right",))
        stack.callback(cam.close)
        cam.start()
        xr_source = TeleVuerWrapper(False, display_mode="pass-through",arm_reference_mode="head_yaw")
        stack.callback(xr_source.close)
        scanner = BarcodeReceiver() if args.barcode_scanner else None
        if scanner:
            stack.callback(scanner.close)
            scanner.begin(time.monotonic_ns())
        def new_writer():
            return EpisodeWriter(str(args.task_dir), task_goal=args.prompt, frequency=args.hz,
                                 image_size=cfg["cameras"]["image_size"], rerun_log=False,
                                 extra_info={"camera_mapping": CAMERAS})

        shared_writer = None
        if args.record_format == "lerobot_v3" and args.execute:
            from teleop.utils.v3_writer import V3Writer
            import json
            root = Path(str(args.task_dir) + "_lerobot_v3")
            info = root / "meta/info.json"
            if info.exists() and "action_source_id" not in json.loads(info.read_text())["features"]:
                raise ValueError("Choose a new --task-dir for full episodes with action_source_id")
            shared_writer = V3Writer(str(root), task_goal=args.prompt,
                                     frequency=args.hz, extra_info={"camera_mapping": CAMERAS},
                                     include_scan=bool(scanner))
            stack.callback(shared_writer.close)

        recorder = None

        def finish_episode(discard=False):
            nonlocal recorder
            if recorder is None:
                return
            writer, recorder = recorder, None
            if discard:
                writer.discard_episode()
            if writer is shared_writer:
                if not discard:
                    writer.save_episode()
            else:
                writer.close()

        stack.callback(finish_episode)
        client = PolicyClient(cfg["policy"])
        stack.callback(client.close)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        stack.callback(ctrl.freeze)
        pending = None

        def reset_for_preview():
            if args.execute:
                print("Resetting both arms before preview.", flush=True)
                move_to_reset(ctrl.backend, ctrl.kin, cfg, 5.0, joint_limits(cfg))

        reset_for_preview()
        active = False
        mapper = None
        last_flag = False
        preview_ready = False
        warming = True
        rtc = args.rtc
        delay = 1
        plan_deadline = 0.0
        seq = 0
        last_target = None
        print("Preview only. B+Y starts/saves, A+X discards. Y/B take left/right, X/A release.", flush=True)
        while True:
            tick = time.monotonic()
            xr = xr_source.get_tele_data()
            live = motion_input_is_live(xr.motion_data_ready, xr.motion_data_timestamp, .3)
            # Require neutral buttons after startup or tracking loss.
            buttons = ControllerButtons.from_tele_data(xr)
            commands = None
            if not live:
                mapper = None
            elif mapper is None:
                if not (buttons.x or buttons.y or buttons.a or buttons.b):
                    mapper = ControllerControlMapper()
            else:
                commands = mapper.update(buttons)
            toggle = commands is not None and commands.record_toggle_requested
            discard = commands is not None and commands.quit_requested
            if active and (not live or toggle or discard):
                ctrl.freeze()
                arb.invalidate()
                arb.held = (False, False)
                active = False
                finish_episode(discard=bool(discard))
                mapper = None
                preview_ready = False
                if live:
                    reset_for_preview()
                else:
                    print("XR lost. Episode interrupted, holding without reset.", flush=True)
                print("Preview only. B+Y starts a new episode.", flush=True)
                continue
            if toggle and not preview_ready:
                print("Waiting for a fresh preview. Press B+Y again when ready.", flush=True)
                continue
            if toggle:
                # Never execute a prediction made during preview.
                arb.invalidate()
                active = True
                last_target = None
                print("Rollout started.", flush=True)
            held = list(arb.held)
            if active and commands:
                for key in commands.arm_commands:
                    held[0 if key in ("x", "y") else 1] = key in ("y", "b")
            held = tuple(held)
            state, poses = ctrl.snapshot()
            frames = cam.snapshot()
            ns = time.monotonic_ns()
            meta = scanner.frame(ns) if scanner else {"scan_success":False,"scan_trigger":False,"barcode":None}
            flag = meta["scan_success"]
            if flag != last_flag:
                arb.invalidate()
                last_flag = flag
            edge = arb.transition(held,xr,state,poses)
            if edge:
                ctrl.freeze()
                last_target = None
            human = any(held)
            feedback = joint_state_vector(state)
            images = {cfg["policy"]["image_keys"][k]: v["image"] for k,v in frames.items()}
            expires = min(state["received_monotonic_s"],*(v["received_monotonic_s"] for v in frames.values())) + cfg["policy"]["max_observation_age_s"]
            now = time.monotonic()
            if arb.chunk and now >= plan_deadline:
                ctrl.freeze()
                arb.invalidate()
                last_target = None
            if warming and pending is not None and pending.done():
                pending.result()
                pending = None
                warming = False
            if pending and pending.done():
                if epoch == arb.epoch and not human:
                    chunk = pending.result()[:args.max_execute]
                    if rtc:
                        delay = max(1, math.ceil((now - requested) / period))
                    if active and now < deadline:
                        # Skip time already covered by the old plan during inference.
                        offset = max(overlap - len(arb.chunk), int((now-requested)/period)) if overlap else 0
                        if offset < len(chunk):
                            arb.chunk.clear()
                            arb.chunk.extend(chunk[offset:])
                            plan_deadline = deadline
                    elif not active and not preview_ready and now < deadline:
                        print("TTRTC preview received." if rtc else "Policy preview received.", flush=True)
                        preview_ready = True
                pending = None

            row = None
            if human:
                row = arb.correction(xr, state["q14"], ctrl.kin, limits, edge)
                expires = min(expires, xr.motion_data_timestamp + .3)
            else:
                if pending is None and (not arb.chunk or (rtc and len(arb.chunk) <= args.rtc_prefix_len)):
                    seq += 1
                    obs = {**images, "observation/state":np.r_[np.float32(flag),feedback] if scanner else feedback,
                           "prompt":args.prompt,"_unitree":{"sequence":seq,"scan_success":flag}}
                    overlap = len(arb.chunk)
                    if overlap:
                        prefix = np.asarray(arb.chunk, dtype=np.float32)
                        prefix[:, [7, 15]] = np.clip(prefix[:, [7, 15]], *limits)
                        obs["rtc_prefix"] = prefix
                        obs["rtc_delay"] = min(delay, overlap)
                    epoch, deadline = arb.epoch, expires
                    requested = time.monotonic()
                    if warming:
                        print("Warming up policy. No actions will be executed.", flush=True)
                        pending = pool.submit(warmup_policy, client, obs, rtc, args.rtc_prefix_len,
                                              args.warmup_timeout_s)
                        seq += int(rtc)
                    else:
                        pending = pool.submit(predict, client, obs, len(obs["observation/state"]), rtc)
                if arb.chunk:
                    row = arb.chunk.popleft().copy()
                    row[[7, 15]] = np.clip(row[[7, 15]], *limits)
                    expires = min(expires, plan_deadline)
            if active and args.execute and recorder is None:
                recorder = shared_writer or new_writer()
                if not recorder.create_episode(start_ns=ns):
                    raise RuntimeError("Unable to open rollout episode")
            source = "hold"
            if active and row is not None:
                ctrl.apply(None, expires, joint_positions=np.r_[row[:7],row[8:15]],
                           gripper_positions=row[[7,15]], wait_for_arrival=False)
                last_target = row
                source = "human" if human else "policy"
            if recorder is not None:
                # Keep the time axis continuous across inference waits.
                row = feedback if last_target is None else last_target
                rgb = (images["observation/images/high"],frames["head"]["head_views"]["right"],
                       images["observation/images/left_wrist"],images["observation/images/right_wrist"])
                recorder.add_item({k:im[:,:,::-1].copy() for k,im in zip(CAMERAS,rgb)},
                                  states=parts(feedback),actions=parts(row),unitree=meta,
                                  timestamps={"monotonic_ns":ns,"episode_s":recorder.get_episode_elapsed_s(ns),
                                              "state_received_ns":round(state["received_monotonic_s"]*1e9)},
                                  quality={"cameras": {
                                      src: {"received_monotonic_ns":round(frames[key]["received_monotonic_s"]*1e9)}
                                      for src,key in zip(CAMERAS, ("head","head",left_stream,right_stream))}},
                                  operator={"action_source":source, "action_source_id":SOURCE_ID[source],
                                            "left_clutch":held[0],"right_clutch":held[1]})
            time.sleep(max(0,period-(time.monotonic()-tick)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",required=True)
    p.add_argument("--prompt",required=True)
    p.add_argument("--task-dir",type=Path,default=Path.home()/"g1d_dataset/dagger")
    p.add_argument("--hz",type=int,default=30)
    p.add_argument("--max-execute",type=int,default=20)
    p.add_argument("--warmup-timeout-s", type=float, default=120.0,
                   help="reply timeout per startup warmup request only (seconds)")
    p.add_argument("--rtc", action="store_true", help="require a TTRTC server and overlap replanning")
    p.add_argument("--rtc-prefix-len", type=int, default=8, help="replan with this many actions remaining")
    p.add_argument("--barcode-scanner",action="store_true")
    p.add_argument("--execute",action="store_true",help="reset arms at startup, then enable B+Y execution and full recording")
    p.add_argument("--record-format", choices=("raw","lerobot_v3"), default="raw")
    args = p.parse_args()
    if not 0 < args.hz <= 250 or not 0 < args.max_execute <= 64 or not args.prompt.strip():
        p.error("Invalid frequency, action count or empty prompt")
    if not math.isfinite(args.warmup_timeout_s) or args.warmup_timeout_s <= 0:
        p.error("--warmup-timeout-s must be finite and positive")
    if args.rtc and not 1 <= args.rtc_prefix_len <= min(10, args.max_execute - 1):
        p.error("TTRTC requires 1 <= prefix length <= 10 and prefix length < max-execute")
    try:
        run(args)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
