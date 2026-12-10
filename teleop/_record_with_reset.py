"""Run the G1-D recorder and reset controller in turn."""

import signal
import subprocess
import sys


def run_child(command):
    """Relay terminal interrupts to the child, leaving its workers to close normally."""
    child = None
    interrupted = False
    interrupt_sent = False
    shutdown_signal = None

    def interrupt(signum, _frame):
        nonlocal interrupted, interrupt_sent, shutdown_signal
        if signum != signal.SIGINT:
            shutdown_signal = signum
        interrupted = True
        if child is not None and not interrupt_sent:
            interrupt_sent = True
            child.send_signal(signal.SIGINT)

    previous_handlers = {
        sig: signal.signal(sig, interrupt)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    }
    try:
        child = subprocess.Popen(command, start_new_session=True)
        if interrupted:
            interrupt(signal.SIGINT, None)
        status = child.wait()
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)

    if shutdown_signal is not None:
        raise SystemExit(128 + shutdown_signal)
    return status if status >= 0 else 128 - status


def main():
    simulation, interface, *record_command = sys.argv[1:]
    while True:
        print("Starting recorder under reset supervisor. Ctrl+C stops the recorder.", flush=True)
        status = run_child(record_command)
        if status == 2:  # Invalid arguments reported by argparse.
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
