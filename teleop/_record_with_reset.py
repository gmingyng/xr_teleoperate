"""Run the G1-D recorder and reset controller in turn."""

import os
import select
import signal
import subprocess
import sys
import time


def hold_reset_until_enter(read_joints, send_target, *, frequency, speed, logger, finish_episode=None):
    """Keep the existing publisher active while moving to zero and waiting."""
    import numpy as np

    period = 1.0 / frequency
    step = speed * period
    zero = np.zeros(14)
    stdin_fd = sys.stdin.fileno()
    logger.info("Returning both arms to reset; DDS output stays active.")
    while True:
        start = time.monotonic()
        measured = read_joints()
        if not np.isfinite(measured).all():
            raise ValueError("Invalid arm feedback during reset")
        arrived = np.max(np.abs(measured)) <= min(0.04, step)
        send_target(zero if arrived else measured - np.clip(measured, -step, step))
        if finish_episode is not None:
            finish_episode()
            finish_episode = None
        if arrived:
            break
        time.sleep(max(0.0, period - (time.monotonic() - start)))

    logger.info("Holding reset. Press Enter to enable recording or Ctrl+C to exit.")
    while select.select([stdin_fd], [], [])[0]:
        key = os.read(stdin_fd, 1)
        if not key:
            raise SystemExit(130)
        if key == b"\n":
            return


def run_child(command, *, repeat_interrupt=False):
    """Relay terminal interrupts to the child, leaving its workers to close normally."""
    child = None
    pending_signal = None
    interrupt_sent = False
    shutdown_signal = None

    def forward(signum):
        nonlocal interrupt_sent
        if not interrupt_sent or repeat_interrupt:
            interrupt_sent = True
            child.send_signal(signum)

    def interrupt(signum, _frame):
        nonlocal pending_signal, shutdown_signal
        if signum != signal.SIGINT:
            shutdown_signal = signum
            signum = signal.SIGTERM if repeat_interrupt else signal.SIGINT
        if child is None:
            pending_signal = signum
        else:
            forward(signum)

    previous_handlers = {
        sig: signal.signal(sig, interrupt)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    }
    try:
        child = subprocess.Popen(command, start_new_session=True)
        if pending_signal is not None:
            forward(pending_signal)
        status = child.wait()
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)

    if shutdown_signal is not None:
        raise SystemExit(128 + shutdown_signal)
    return status if status >= 0 else 128 - status


def main():
    simulation, interface, *record_command = sys.argv[1:]
    continuous_hold = "--continuous-reset-hold" in record_command
    while True:
        print("Starting recorder under reset supervisor.", flush=True)
        status = run_child(record_command, repeat_interrupt=continuous_hold)
        if status == 2 or (continuous_hold and status == 130):
            return status

        print(f"Recorder exited (status {status}).", flush=True)
        if simulation == "true":
            try:
                input("Simulation stopped. Press Enter to restart or Ctrl+C to exit. ")
            except EOFError:
                return 1
        else:
            status = run_child([
                sys.executable, "../unitree_openpi/scripts/reset_dual_arms.py",
                "--execute", "--interface", interface, "--wait-for-enter",
            ])
            if status:
                return status


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
