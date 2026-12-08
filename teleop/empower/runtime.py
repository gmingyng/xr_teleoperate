"""Online learner and recording-session adapter. All commands are joint positions in radians."""
import copy
import logging
import math
import threading
import time
from queue import Empty, SimpleQueue

import numpy as np
import torch

from .learner import Replay, SAC
from .vision import Vision

JOINTS = 14
SCALE = .05
STATE = 384 + 4 * JOINTS
ONE = np.float32


class Trainer:
    def __init__(self, utd, directory):
        self.assist = SAC(STATE, JOINTS)
        self.damping = SAC(STATE, 1)
        self.replay = Replay()
        self.inbox = SimpleQueue()
        self.snapshot = None
        self.error = None
        self.utd = utd
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=False)
        self.thread = threading.Thread(target=self.run, daemon=True, name="empower-sac")
        self.thread.start()

    def run(self):
        credit = updates = episodes = 0
        try:
            while True:
                try:
                    item = self.inbox.get_nowait() if credit else self.inbox.get()
                    if item is None:
                        break
                    rows, success = item
                except Empty:
                    rows = None
                if rows:
                    episodes += 1
                    # Persist raw learning tuples and the operator's label for subsequent offline use.
                    np.savez_compressed(self.directory / f"episode-{episodes:05d}.npz",
                                        success=success, **{f"field{i}": np.stack(v)
                                        for i, v in enumerate(zip(*rows))})
                    buffer = self.replay.prior if episodes <= 5 else self.replay.online
                    buffer.extend(rows)
                    credit += len(rows) * self.utd
                if credit:
                    batch = self.replay.batch(64)
                    self.assist.update(batch)
                    self.damping.update(batch, damping=True)
                    updates += 1
                    credit -= 1
                    if updates % 16 == 0 or not credit:
                        self.snapshot = (episodes, (copy.deepcopy(self.assist.policy).eval(),
                                         copy.deepcopy(self.damping.policy).eval()))
            if updates:
                torch.save(dict(assist=self.assist.policy.state_dict(), damping=self.damping.policy.state_dict(),
                                episodes=episodes, updates=updates), self.directory / "policies.pt")
        except Exception as exc:
            self.error = exc
            logging.exception("Empower learner stopped")

    def close(self):
        self.inbox.put(None)
        self.thread.join()


class Session:
    def __init__(self, model, directory, utd, apply, variance_scale):
        torch.set_num_threads(1)
        self.vision = Vision(model)
        self.trainer = Trainer(utd, directory)
        self.apply = apply
        self.variance_scale = variance_scale
        self.last_image = None
        self.fallback_stamp = None
        self.completed = 0
        self.override = False
        self.rows = []
        self.cut()

    def cut(self):
        self.prev = None
        self.segment_start = len(self.rows)
        self.previous_target = None
        self.gains = np.zeros(2)
        self.last_stamp = -1

    def begin(self):
        self.rows = []
        self.override = False
        self.cut()

    def finish(self, success):
        if self.rows:
            if len(self.rows) > self.segment_start:
                self.rows[-1][4][:] = success
                self.rows[-1][6][:] = 1
            self.trainer.inbox.put((self.rows, bool(success)))
            self.completed += 1
        else:
            logging.warning("Empower episode had no valid consecutive observations; warm-up count unchanged")
        self.begin()

    @torch.inference_mode()
    def step(self, frame, q, dq, human, lower, upper):
        if self.vision.error or self.trainer.error:
            raise RuntimeError("Empower worker failed") from (self.vision.error or self.trainer.error)
        now = time.monotonic()
        stamp = getattr(frame, "received_monotonic_ns", None)
        bgr = frame.bgr if frame is not None else None
        if stamp is None and bgr is not None:
            # Older TeleImager returns the same decoded array until the next packet arrives.
            if bgr is not self.last_image:
                self.fallback_stamp = time.monotonic_ns() if self.last_image is not None else None
                self.last_image = bgr
            stamp = self.fallback_stamp
            now = time.monotonic()
        if stamp is None or bgr is None or not 0 <= now - stamp * 1e-9 < .5:
            self.cut()
            return human
        if stamp != self.last_stamp:
            self.vision.submit(frame.bgr, stamp)
            self.last_stamp = stamp
        latest = self.vision.latest
        if latest is None or now - latest[0] * 1e-9 > .5:
            self.cut()
            return human
        previous = human if self.previous_target is None else self.previous_target
        state = np.concatenate((latest[1], q, dq, human, previous)).astype("float32")
        if not np.isfinite(state).all():
            self.cut()
            return human
        if self.prev is not None:
            s, a, d, pos, vel, rejected, veto, then = self.prev
            dt = now - then
            if 0 < dt < .25:
                acceleration = np.mean(np.square((dq - vel) / dt))
                tracking = np.mean(np.square((q - s[-28:-14]) / SCALE))
                vibration = -min(acceleration * .001 + tracking * .05, 10.)
                self.rows.append([s, state, a, d, ONE([0]), ONE([vibration]), ONE([0]), pos, rejected, veto])
            else:
                self.gains[:] = 0
                previous = human
        h = np.clip((human - q) / SCALE, -1, 1)
        a = rejected = h
        strength = 0.
        veto = False
        snapshot = self.trainer.snapshot
        if self.completed >= 5 and snapshot and snapshot[0] >= 5 and self.apply:
            _, models = snapshot
            st = torch.from_numpy(state)[None]
            proposals = []
            for i, policy in enumerate(models):
                proposal = policy.action(st)
                var = policy.values(st, proposal).var(0, unbiased=False).item()
                if not torch.isfinite(proposal).all() or not math.isfinite(var):
                    self.cut()
                    return human
                target_gain = .25 * max(0., 1 - var / self.variance_scale)
                self.gains[i] = min(target_gain, self.gains[i] + .01)
                proposals.append(proposal[0].numpy())
            rejected = h + self.gains[0] * (proposals[0] - h)
            if self.override:
                veto = np.max(np.abs(rejected - h)) > 1e-4
            else:
                a = rejected
                strength = self.gains[1] * float((proposals[1][0] + 1) / 2)
        offset = SCALE * (a - h)
        assist_target = human + offset
        # A bounded low-pass correction acts on high-frequency motion in the target.
        correction = strength * np.clip(previous - assist_target, -SCALE, SCALE)
        result = np.clip(assist_target + correction, lower, upper) if np.any(offset) or strength else human
        self.previous_target = result.copy()
        positive = self.override or np.array_equal(a, h)
        self.prev = (state, a.astype("float32"), ONE([8 * strength - 1]), ONE([positive]), dq.copy(),
                     rejected.astype("float32"), ONE([veto]), now)
        return result

    def close(self):
        self.vision.close()
        self.trainer.close()
