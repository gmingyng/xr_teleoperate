"""Bounded frame handoff from tv to one LeRobot v3 writer in its own environment."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import fcntl
import os
from pathlib import Path
import pickle
from queue import SimpleQueue
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Event, Lock, Thread
import time

import numpy as np


class V3Writer:
    def __init__(self, task_dir, task_goal, frequency, extra_info, *, scanner=None, include_scan=None,
                 on_episode_started=None, on_episode_saving=None, on_episode_saved=None, worker_stderr=None,
                 **unused):
        self.scanner = scanner
        self.on_episode_started = on_episode_started
        self.on_episode_saving = on_episode_saving
        self.on_episode_saved = on_episode_saved
        self.include_scan = (scanner is not None) if include_scan is None else bool(include_scan)
        self.goal = task_goal
        self.mapping = extra_info["camera_mapping"]
        if set(self.mapping.values()) != {"cam_left_high","cam_right_high","cam_left_wrist","cam_right_wrist"}:
            raise ValueError("Expected four G1-D cameras")
        if frequency != int(frequency) or frequency <= 0:
            raise ValueError("LeRobot fps must be a positive integer")
        root = Path(task_dir).expanduser().absolute()
        root.parent.mkdir(parents=True, exist_ok=True)
        self.lock = open(root.parent / ("."+root.name+".writer.lock"), "a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        repo = Path(__file__).resolve().parents[2]
        env = dict(os.environ, PYTHONPATH=f"{repo}:{repo}/lerobot/src",
                   HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1")
        python = os.environ.get("LEROBOT_PYTHON", str(Path.home()/"miniconda3/envs/unitree_lerobot/bin/python"))
        self.proc = subprocess.Popen([python,__file__,str(root),str(int(frequency)),str(int(self.include_scan))], env=env,
                                     stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=worker_stderr)
        try:
            if self.proc.stdout.readline() != b"READY\n":
                raise RuntimeError("LeRobot writer failed to initialize; see stderr")
        except BaseException:
            self.proc.stdin.close()
            self.proc.wait()
            self.lock.close()
            raise
        self.queue = SimpleQueue()
        self.slots = BoundedSemaphore(1024)
        self.save_lock = Lock()
        self.pending_saves = 0
        self.start = None
        self.failed = None
        self.dropped = False
        self.episode_dropped = Event()
        self.thread = Thread(target=self._send, daemon=True)
        self.thread.start()

    def _send(self):
        try:
            while True:
                cmd,payload = self.queue.get()
                if cmd == "frame":
                    episode_dropped, payload = payload
                    if episode_dropped.is_set():
                        self.slots.release()
                        continue
                pickle.dump((cmd,payload),self.proc.stdin,protocol=5)
                self.proc.stdin.flush()
                if cmd=="frame":
                    self.slots.release()
                elif cmd=="save":
                    reply = self.proc.stdout.readline()
                    if reply not in (b"SAVE_DONE\n", b"SAVE_EMPTY\n"):
                        raise RuntimeError("LeRobot worker did not acknowledge the save")
                    if reply == b"SAVE_DONE\n" and self.on_episode_saved is not None:
                        self.on_episode_saved()
                    if reply == b"SAVE_EMPTY\n":
                        print("LeRobot episode not saved: no frames were captured", file=sys.stderr, flush=True)
                    with self.save_lock:
                        self.pending_saves -= 1
                if cmd=="close":
                    break
        except Exception as exc:
            self.failed = exc
        finally:
            self.proc.stdin.close()

    def _check_worker(self):
        if self.failed or self.proc.poll() is not None:
            raise RuntimeError("LeRobot writer exited; inspect stderr") from self.failed

    def is_ready(self):
        self._check_worker()
        return self.start is None

    def is_saving(self):
        self._check_worker()
        with self.save_lock:
            return self.pending_saves > 0

    def create_episode(self, episode_id=None, *, start_ns=None):
        if episode_id is not None:
            raise ValueError("v3 assigns consecutive episode indices")
        if not self.is_ready():
            return False
        self.start=time.monotonic_ns() if start_ns is None else start_ns
        self.dropped=False
        self.episode_dropped = Event()
        if self.scanner:
            self.scanner.begin(self.start)
        if self.on_episode_started is not None:
            self.on_episode_started()
        return True

    def get_episode_elapsed_s(self, ns):
        return (ns-self.start)/1e9

    def add_item(self, colors, states, actions, timestamps, operator, unitree=None, quality=None, *,
                 wait_for_slot=False, **unused):
        self.is_ready()
        if self.start is None or self.dropped:
            return
        if wait_for_slot:
            while not self.slots.acquire(timeout=0.25):
                self._check_worker()
        elif not self.slots.acquire(blocking=False):
            print("LeRobot queue full: discarding this incomplete episode",file=sys.stderr,flush=True)
            self.dropped=True
            self.episode_dropped.set()
            self.queue.put(("discard",None))
            return
        ns=timestamps["monotonic_ns"]
        scan=self.scanner.frame(ns) if self.scanner else (unitree or {})
        flag=bool(scan.get("scan_success",False))
        def vector(values):
            return np.concatenate([values[k]["qpos"] for k in ("left_arm","right_arm","left_ee","right_ee")]).astype(np.float32)
        state=np.r_[np.float32(flag),vector(states)] if self.include_scan else vector(states)
        barcode=(scan.get("barcode") or "").encode("ascii")
        frame={"observation.state":state,"action":vector(actions),
               "task":self.goal,"episode_s":np.array([timestamps["episode_s"]],np.float64),
               "scan_trigger":np.array([scan.get("scan_trigger",False)],np.uint8),
               "barcode_ascii":np.frombuffer(barcode.ljust(14,b"\0"),np.uint8).copy(),
               "clutch":np.array([operator.get(side+"_clutch", operator.get(side+"_grip_pressed", False)) for side in ("left","right")],np.uint8)}
        if "action_source_id" in operator:
            frame["action_source_id"] = np.array([operator["action_source_id"]], dtype=np.uint8)
        cameras = (quality or {}).get("cameras", {})
        frame["sample_monotonic_ns"] = np.array([ns], dtype=np.int64)
        frame["state_received_ns"] = np.array([timestamps.get("state_received_ns", -1)], dtype=np.int64)
        tick = timestamps.get("robot_tick")
        frame["robot_tick"] = np.array([-1 if tick is None else tick], dtype=np.int64)
        for src,name in self.mapping.items():
            received = cameras.get(src, {}).get("received_monotonic_ns")
            frame["received_ns."+name] = np.array([-1 if received is None else received], dtype=np.int64)
            frame["observation.images."+name]=np.ascontiguousarray(colors[src][:,:,::-1])
        self.queue.put(("frame", (self.episode_dropped, frame)))

    def _finish(self,command,summary=None):
        if self.start is None:
            return False
        if self.scanner:
            summary=self.scanner.finish()
        if not self.dropped:
            if command == "save":
                if self.on_episode_saving is not None:
                    self.on_episode_saving()
                with self.save_lock:
                    self.pending_saves += 1
            self.queue.put((command,summary))
        self.start=None
        return True

    def save_episode(self, *, scan_summary=None):
        return self._finish("save", scan_summary)

    def discard_episode(self):
        return self._finish("discard")

    def close(self):
        try:
            self.save_episode()
            self.queue.put(("close",None))
            self.thread.join()
            if self.proc.wait() or self.failed:
                raise RuntimeError("v3 writer failed; inspect stderr") from self.failed
        finally:
            self.lock.close()


class ParallelPngWriter:
    def __init__(self, cv2, pool):
        self.cv2 = cv2
        self.pool = pool
        self.pending = deque()
        self.png_options = [cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_STRATEGY,
                            cv2.IMWRITE_PNG_STRATEGY_RLE]

    def save_image(self, image, fpath):
        if len(self.pending) >= 32:
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(self.write_png, image, fpath))

    def write_png(self, image, fpath):
        bgr = self.cv2.cvtColor(image, self.cv2.COLOR_RGB2BGR)
        if not self.cv2.imwrite(str(fpath), bgr, self.png_options):
            raise OSError(f"Failed to write camera frame {fpath}")

    def wait_until_done(self):
        while self.pending:
            self.pending.popleft().result()


def worker(root,fps,include_scan=False):
    import cv2  # Load OpenCV in the encoder environment before torchvision.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from data_processing.constants import ROBOT_CONFIGS
    motors = list(ROBOT_CONFIGS["Unitree_G1_Dex1"].motors)
    state_names = ["scan_success", *motors] if include_scan else motors
    staging = nullcontext(None) if root.exists() else TemporaryDirectory(prefix="."+root.name+"-", dir=root.parent)
    cv2.setNumThreads(1)
    with staging as staging_dir, ThreadPoolExecutor(max_workers=4) as pool:
        staging_root = Path(staging_dir) / root.name if staging_dir is not None else None
        write_dataset(root, fps, motors, state_names, staging_root, ParallelPngWriter(cv2, pool), LeRobotDataset)


def write_dataset(root, fps, motors, state_names, staging_root, image_writer, LeRobotDataset):
    import json

    ds=None
    if root.exists():
        info=json.loads((root/"meta/info.json").read_text())
        state_info=info["features"].get("observation.state",{})
        if (info["codebase_version"]!="v3.0" or info["fps"]!=fps or "barcode_ascii" not in info["features"]
                or state_info.get("shape")!=[len(state_names)] or state_info.get("names")!=state_names):
            raise ValueError("Output is not a compatible G1-D v3 recording")
        ds=LeRobotDataset(root.name,root=root,video_backend="pyav")
        ds.image_writer = image_writer
    # Keep protocol messages separate from the dataset library's output.
    replies = sys.stdout
    sys.stdout = sys.stderr
    print("READY", file=replies, flush=True)
    count=0
    while True:
        try:
            command,frame=pickle.load(sys.stdin.buffer)
        except EOFError:
            command,frame="close",None
        if command=="frame":
            if ds is None:
                features={"observation.state":{"dtype":"float32","shape":(len(state_names),),"names":state_names},
                          "action":{"dtype":"float32","shape":(16,),"names":motors}}
                for k in frame:
                    if k in features or k == "task" or k.startswith("observation.images."):
                        continue
                    features[k]={"dtype":str(frame[k].dtype),"shape":frame[k].shape,"names":None}
                for k in frame:
                    if k.startswith("observation.images."):
                        features[k]={"dtype":"video","shape":frame[k].shape,"names":["height","width","channel"]}
                ds=LeRobotDataset.create(root.name,root=staging_root,fps=fps,features=features,robot_type="Unitree_G1_Dex1")
                ds.image_writer = image_writer
            # Existing recordings retain their original feature schema when appended.
            for key in list(frame):
                if (key in ("sample_monotonic_ns","state_received_ns","robot_tick") or key.startswith("received_ns.")) and key not in ds.features:
                    del frame[key]
            ds.add_frame(frame)
            count+=1
        elif command=="save":
            if not count:
                print("SAVE_EMPTY", file=replies, flush=True)
                continue
            index=ds.meta.total_episodes
            ds.save_episode()
            if staging_root is not None:
                ds.finalize()
                staging_root.rename(root)
                staging_root = None
                ds = LeRobotDataset(root.name,root=root,video_backend="pyav")
                ds.image_writer = image_writer
            if frame and frame.get("scan_event"):
                with (root/"meta/scan_events.jsonl").open("a") as f:
                    print(json.dumps({"episode_index":index,**frame}),file=f)
            count=0
            print("SAVE_DONE", file=replies, flush=True)
        elif command in ("discard","close") and count:
            ds.clear_episode_buffer(delete_images=True)
            count=0
        if command=="close":
            if ds is not None:
                ds.finalize()
            return


if __name__=="__main__":
    worker(Path(sys.argv[1]),int(sys.argv[2]),bool(int(sys.argv[3])) if len(sys.argv)>3 else False)
