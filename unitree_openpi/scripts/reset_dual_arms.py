"""G1-D dual-arm reset entry point."""
import math
import os
from pathlib import Path
import select
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from unitree_openpi.robot_ctrl.joint_motion import check_target
from unitree_openpi.scripts._motion import motion_parser, motion_session


def move_to_reset(backend, kin, config, duration, limits):
    """Move an already acquired backend to zero and wait for measured arrival."""
    dt = 1.0 / config["motion"]["command_hz"]
    def send(q):
        state = backend.read()
        kin.update_state(state)
        backend.command(check_target(q, limits), kin.gravity(state["q14"]))

    state = backend.read()
    center = check_target(state["q14"], limits)
    kin.update_state(state)
    goal = check_target(np.zeros(14), limits)
    # Cubic interpolation has peak speed 1.5 * displacement / duration.
    duration = max(duration, 1.5 * np.max(np.abs(goal-center)) / config["motion"]["max_speed_rad_s"])
    start = time.monotonic()
    while True:
        elapsed = min(time.monotonic() - start, duration)
        fraction = elapsed / duration
        q = center + (goal-center) * (3*fraction**2 - 2*fraction**3)
        send(q)
        if elapsed >= duration:
            break
        time.sleep(dt)
    deadline = time.monotonic() + config["motion"]["settle_timeout_s"]
    while True:
        send(goal)
        if np.max(np.abs(backend.read()["q14"] - goal)) <= config["motion"]["arrival_tolerance_rad"]:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("arms did not reach the final joint target")
        time.sleep(dt)
    return goal


def run_reset(backend, kin, config, duration, hold, limits, *, wait_for_enter=False):
    state = backend.read()
    kin.update_state(state)
    center = check_target(state["q14"], limits)
    backend.acquire(state["grip_q2"], state["waist_q3"], kin.gravity(center))
    goal = move_to_reset(backend, kin, config, duration, limits)
    if wait_for_enter:
        print("Holding reset. Press Enter to restart recording or Ctrl+C to exit.", flush=True)
    else:
        print("Motion complete; holding target. Ctrl+C releases DDS." if hold else "Motion complete; releasing DDS.", flush=True)
    dt = 1.0 / config["motion"]["command_hz"]
    stdin_fd = sys.stdin.fileno() if wait_for_enter else None
    while hold:
        state = backend.read()
        kin.update_state(state)
        backend.command(goal, kin.gravity(state["q14"]))
        if stdin_fd is None:
            time.sleep(dt)
        elif select.select([stdin_fd], [], [], dt)[0]:
            key = os.read(stdin_fd, 1)
            if not key:
                raise SystemExit("Terminal input closed; releasing DDS.")
            if key == b"\n":
                return


def main():
    parser = motion_parser("reset")
    parser.add_argument("--duration", type=float, default=5.0)
    finish = parser.add_mutually_exclusive_group()
    finish.add_argument("--release-on-finish", action="store_true")
    finish.add_argument("--wait-for-enter", action="store_true",
                        help="Hold the reset target until Enter is pressed, then release DDS")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    with motion_session(args) as (backend, kin, config, limits):
        hold = args.wait_for_enter or not (args.mock or args.release_on_finish)
        run_reset(backend, kin, config, args.duration, hold, limits, wait_for_enter=args.wait_for_enter)


if __name__ == "__main__":
    main()
