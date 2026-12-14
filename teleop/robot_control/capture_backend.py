"""Supervise the capture controller through the G1-D joint backend interface."""
import time

import numpy as np

from unitree_openpi.robot_ctrl.dex1 import Dex1Limiter, configure_internal_dex1
from unitree_openpi.robot_ctrl.dds import ARM_SLOTS, GRIP_SLOTS, G1DDSBackend
from unitree_openpi.robot_ctrl.kinematics import G1DKinematics


class CaptureKinematics(G1DKinematics):
    """Retain the policy's workspace checks but use the recorder's gravity model."""

    def __init__(self, config, arm_ik):
        super().__init__(config)
        self.robot = arm_ik.reduced_robot

    def gravity(self, q):
        q = self.check_joints(q)
        return self.pin.computeGeneralizedGravity(self.robot.model, self.robot.data, q).copy()


class CaptureBackend(G1DDSBackend):
    """Use the main recorder's only subscriber, command builder and publishing thread.

    The parent supplies state validation, target handoff and tracking checks.
    Its transport setup and publishing loop are never started.
    """

    def __init__(self, config):
        super().__init__(config)
        configure_internal_dex1(self.config)

    def connect(self):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from teleop.robot_control.robot_arm import (
            G1_29_Arm_Internal_Dex1_Controller, G1_29_Arm_JointIndex,
            kTopicLowCommand_Debug, kTopicLowState,
        )
        if self._closed or hasattr(self, "arm"):
            raise RuntimeError("Cannot reuse capture backend")
        if (not self._internal or self.device["lowcmd_topic"] != kTopicLowCommand_Debug
                or self.device["lowstate_topic"] != kTopicLowState
                or tuple(map(int, G1_29_Arm_JointIndex)) != ARM_SLOTS):
            raise ValueError("Expected G1-29 internal Dex1 and capture DDS topics")
        ChannelFactoryInitialize(int(self.device["domain_id"]), self.device["interface"])
        self.arm = G1_29_Arm_Internal_Dex1_Controller(
            on_state=lambda msg: self._receive("arm", msg),
            gripper_target=lambda measured, previous: self._grip_target.copy(),
            dex1=Dex1Limiter(self.config),
            arms_only=True, start_publisher=False)
        if (self.arm.left_index, self.arm.right_index) != GRIP_SLOTS or not np.isclose(
                self.arm.control_dt, self._period):
            raise ValueError("Incompatible internal Dex1 slots or publish rate")
        self._connected = True
        self._baseline = self.read()

    def acquire(self, grip_q2, waist_q3, tau14, *, control_waist=False):
        if control_waist:
            raise ValueError("Capture backend only commands the arms and grippers")
        with self._lock:
            if self._acquired or self._stopped:
                raise RuntimeError("Cannot reacquire controller")
            state = self.read()
            self._mode_machine = self.arm.msg.mode_machine
            if (self._samples["arm"]["mode_machine"] != self._mode_machine
                    or np.max(abs(state["q14"] - self._baseline["q14"])) > self.motion["tracking_tolerance_rad"]
                    or np.max(abs(state["grip_q2"] - grip_q2)) > self.motion["grip_tolerance"]):
                raise RuntimeError("Robot moved or mode changed during acquisition")
            self._initial_q = state["q14"].copy()
            self._initial_tau = np.array(tau14, dtype=float)
            if self._initial_tau.shape != (14,) or not np.isfinite(self._initial_tau).all():
                raise ValueError("Invalid gravity torque")
            self._target_q = self._initial_q.copy()
            self._target_tau = self._initial_tau.copy()
            self._grip_target = state["grip_q2"].copy()
            self._last_sent_grip = self._grip_target.copy()
            self._last_command = time.monotonic()
            self._acquired = True
            self._thread = self.arm.start_publisher(self._cycle)

    def freeze(self):
        with self._lock:
            if not self._acquired:
                return
            super().freeze()
            if self._last_sent_q is None:
                self._target_q = self._initial_q.copy()
                self._target_tau = self._initial_tau.copy()
            self.arm.dex1.history = None
            self._last_command = None

    def _limit(self, q, tau, grip):
        # The shared Dex1 limiter already shaped the gripper command.
        if self._last_sent_q is None:
            return self._initial_q, self._initial_tau, self._last_sent_grip
        if self._stopped or self._last_command is None:
            return self._last_sent_q, self._last_sent_tau, self._last_sent_grip
        delta = q[:14] - self._last_sent_q
        step = self.motion["max_speed_rad_s"] * self._period
        arm = self._last_sent_q + delta / max(1., np.max(abs(delta)) / step)
        return arm, tau[:14], grip

    def _cycle(self):
        with self._lock:
            if self._closed:
                return
            try:
                now = time.monotonic()
                if self._last_command is not None and now - self._last_command > self.motion["action_timeout_s"]:
                    self.freeze()
                if not self._stopped:
                    self._check_tracking_locked(self.read(), now)
                if self._stopped and self._last_sent_q is None:
                    return
                self.arm.ctrl_dual_arm(self._target_q, self._target_tau)
                if self.arm.publish_once(self._limit) is False:
                    raise RuntimeError("LowCmd write failed")
                motors = self.arm.msg.motor_cmd
                self._last_sent_q = np.array([motors[i].q for i in ARM_SLOTS])
                self._last_sent_tau = np.array([motors[i].tau for i in ARM_SLOTS])
                self._last_sent_grip = np.array([motors[i].q for i in GRIP_SLOTS])
                self._last_publish = time.monotonic()
            except Exception as exc:
                self._fault_locked(f"Capture publisher: {exc}")

    def published_grip(self):
        with self._lock:
            return self._last_sent_grip.copy()

    def close(self):
        if self._closed:
            return
        if hasattr(self, "arm"):
            self.arm.running = False
        super().close()
        if hasattr(self, "arm"):
            self.arm.close()

