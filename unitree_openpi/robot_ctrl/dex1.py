"""Shared internal Dex1 limits. One independent filter per publisher."""
import numpy as np


class Dex1Limiter:
    def __init__(self, config):
        settings = config["dex1"]
        self.speed = float(settings["speed_rad_s"])
        self.step = float(settings["feedback_step_rad"])
        tolerance = settings["tracking_tolerance_rad"]
        if tolerance is not None and (not np.isfinite(tolerance) or tolerance <= 0):
            raise ValueError("Dex1 tracking tolerance must be positive or null")
        self.weights = np.asarray(settings["filter_weights"], dtype=float)
        self.limits = np.asarray(config["policy"]["gripper_command_limits"], dtype=float)
        self.kp, self.kd = (float(config["gains"][key][0]) for key in ("gripper_kp", "gripper_kd"))
        if (not np.isfinite([self.speed, self.step]).all() or min(self.speed, self.step) <= 0
                or self.weights.ndim != 1 or np.any(self.weights < 0)
                or not np.isclose(self.weights.sum(), 1)
                or not np.array_equal(self.limits[:, 0], self.limits[:, 1])
                or any(pair[0] != pair[1] for pair in
                       (config["gains"]["gripper_kp"], config["gains"]["gripper_kd"]))):
            raise ValueError("Expected positive Dex1 limits, normalized weights and symmetric hardware")
        self.history = None

    def command(self, target, measured, previous, period):
        if previous is None:
            previous = measured
            self.history = None
        if self.history is None:
            self.history = np.tile(previous, (len(self.weights), 1))
        lo, hi = measured - self.step, measured + self.step
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = np.clip(np.clip(target, *self.limits), lo, hi)
        filtered = np.clip(self.weights @ self.history, lo, hi)
        delta = self.speed * period
        return previous + np.clip(filtered - previous, -delta, delta)


def configure_internal_dex1(config):
    """Enable the shared profile on a private controller configuration."""
    limiter = Dex1Limiter(config)
    config["motion"].update(gripper_speed=limiter.speed,
                            gripper_tracking_tolerance=config["dex1"]["tracking_tolerance_rad"])
    config["dex1_enabled"] = True
