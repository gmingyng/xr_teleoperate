"""Internal Dex1 target shaping from measured motor positions."""
import numpy as np

CONTROLLER_STEP = 0.25


def trigger_target(trigger, limits):
    return np.interp(trigger, (5.0, 7.0), limits)


def make_grip_filter():
    from teleop.utils.weighted_moving_filter import WeightedMovingFilter
    return WeightedMovingFilter(np.array([0.5, 0.3, 0.2]), 2)


def grip_command(target, measured, step, smooth_filter):
    lo, hi = measured - step, measured + step
    command = np.clip(target, lo, hi)
    if smooth_filter:
        smooth_filter.add_data(command)
        command = np.clip(smooth_filter.filtered_data, lo, hi)
    return command
