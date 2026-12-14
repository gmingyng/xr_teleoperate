"""PICO relative tracking shared by demonstration and intervention capture."""
import numpy as np
import pinocchio as pin


def tracked_wrist_target(hand, reference):
    initial_hand, initial_tool, _ = reference
    target = initial_tool.copy()
    target[:3, 3] += hand[:3, 3] - initial_hand[:3, 3]
    target[:3, :3] = hand[:3, :3] @ initial_hand[:3, :3].T @ initial_tool[:3, :3]
    return target


def solve_controller_arms(arm_ik, current_lr_arm_q, poses, hands, arm_modes,
                          wrist_references, hold_targets, *, reset_step=0.0,
                          raise_on_failure=False):
    """Update per-arm anchors and solve both targets in the G1_29 tool frame."""
    targets = list(hands)
    anchored_joints = {}
    for side, pose in enumerate(poses):
        tool = np.eye(4)
        tool[:3, 3] = pose[:3]
        tool[:3, :3] = pin.rpy.rpyToMatrix(pose[3:])
        if arm_modes[side] != "track":
            targets[side] = tool
            continue
        joints = slice(7 * side, 7 * (side + 1))
        if wrist_references[side] is None:
            measured = current_lr_arm_q[joints].copy()
            wrist_references[side] = (hands[side].copy(), tool, measured)
            arm_ik.smooth_filter.reset_channels(joints, measured)
        reference = wrist_references[side]
        targets[side] = tracked_wrist_target(hands[side], reference)
        if np.array_equal(hands[side], reference[0]):
            anchored_joints[side] = reference[2]
    sol_q, sol_tauff = arm_ik.solve_ik(*targets, current_lr_arm_q, raise_on_failure=raise_on_failure)
    if list(arm_modes) != ["track", "track"] or anchored_joints:
        sol_q = sol_q.copy()
        for side, mode in enumerate(arm_modes):
            joints = slice(side * 7, (side + 1) * 7)
            measured = current_lr_arm_q[joints]
            if side in anchored_joints:
                sol_q[joints] = anchored_joints[side]
                arm_ik.smooth_filter.reset_channels(joints, sol_q[joints])
            elif mode == "reset":
                # Limit the requested offset from feedback to one reset update.
                step = reset_step
                sol_q[joints] = measured - np.clip(measured, -step, step)
            elif mode == "hold":
                if hold_targets[side] is None:
                    hold_targets[side] = measured.copy()
                sol_q[joints] = hold_targets[side]
        robot = arm_ik.reduced_robot
        sol_tauff = pin.computeGeneralizedGravity(robot.model, robot.data, sol_q).copy()
    return sol_q, sol_tauff
