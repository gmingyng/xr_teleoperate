import numpy as np
import threading
import time
from enum import IntEnum

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber # dds
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import ( LowCmd_  as hg_LowCmd, LowState_ as hg_LowState) # idl for g1-d
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC

import logging_mp
logger_mp = logging_mp.getLogger(__name__)
from teleop.robot_control.dex1_targets import grip_command, make_grip_filter
from teleop.robot_control.dds_utils import wait_for_dds
from teleop.utils.output_gate import shared_flag_is_set

kTopicLowCommand_Debug  = "rt/lowcmd"
kTopicLowState = "rt/lowstate"

G1_29_Num_Motors = 35
G1_29_Body_Motors = 29

# G1-D lifecycle ready/zero pose. Joint order is left arm (7), right arm (7),
# then waist yaw (1). The physical robot's requested zero pose is all zeros.
G1_29_READY_Q = np.zeros(15, dtype=float)
G1_29_READY_VELOCITY_LIMIT = 0.5
 

class MotorState:
    def __init__(self):
        self.q = None
        self.dq = None

class G1_29_LowState:
    def __init__(self):
        self.mode_machine = None
        self.motor_state = [MotorState() for _ in range(G1_29_Num_Motors)]

class DataBuffer:
    def __init__(self):
        self.data = None
        self.lock = threading.Lock()

    def GetData(self):
        with self.lock:
            return self.data

    def SetData(self, data):
        with self.lock:
            self.data = data

class G1_29_ArmController:
    def __init__(self, simulation_mode = False, output_enabled_in = None):
        logger_mp.info("Initialize G1_29_ArmController...")
        self.q_target = np.zeros(15)
        self.tauff_target = np.zeros(15)
        self.simulation_mode = simulation_mode
        self.output_enabled_in = output_enabled_in

        self.kp_high = 300.0
        self.kd_high = 3.0
        self.kp_low = 80.0
        self.kd_low = 3.0
        self.kp_wrist = 40.0
        self.kd_wrist = 1.5

        self.all_motor_q = None
        self.arm_velocity_limit = 30.0
        self.control_dt = 1.0 / 250.0


        self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Debug, hg_LowCmd)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber(kTopicLowState, hg_LowState)
        self.lowstate_subscriber.Init()
        self.lowstate_buffer = DataBuffer()
        self.lowstate_sub_ready = False

        # initialize subscribe thread
        self.subscribe_thread = threading.Thread(target=self._subscribe_motor_state)
        self.subscribe_thread.daemon = True
        self.subscribe_thread.start()

        wait_for_dds(lambda: self.lowstate_sub_ready, "G1_29_ArmController")

        # initialize hg's lowcmd msg
        self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0
        self.msg.mode_machine = self.get_mode_machine()

        self.all_motor_q = self.get_current_motor_q()
        self.q_target[:] = self.get_current_arm_waist_yaw_q()
        logger_mp.info(f"Current all body motor state q:\n{self.all_motor_q} \n")
        logger_mp.info(f"Current two arms motor state q:\n{self.get_current_dual_arm_q()}\n")
        logger_mp.info("Lock all joints except two arms...")
        arm_indices = set(member.value for member in G1_29_Arm_JointIndex)
        for id in G1_29_JointIndex:
            self.msg.motor_cmd[id].mode = 1
            if id.value in arm_indices:
                if self._Is_wrist_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_wrist
                    self.msg.motor_cmd[id].kd = self.kd_wrist
                else:
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
            else:
                if self._Is_weak_motor(id):
                    if self._Is_waist_yaw(id):
                        self.msg.motor_cmd[id].kp = 100
                        self.msg.motor_cmd[id].kd = 2.0
                    else:
                        self.msg.motor_cmd[id].kp = self.kp_low
                        self.msg.motor_cmd[id].kd = self.kd_low
                else:
                    self.msg.motor_cmd[id].kp = self.kp_high
                    self.msg.motor_cmd[id].kd = self.kd_high
            self.msg.motor_cmd[id].q  = self.all_motor_q[id]
            
            # if id.value == G1_29_Waist_Yaw_JointIndex.kWaistYaw.value:
            #     self.q_target[-1] = self.msg.motor_cmd[id].q 
            #     self.tauff_target[-1] = 0
        logger_mp.info("Lock OK!\n")
        # initialize publish thread
        self.publish_thread = threading.Thread(target=self._ctrl_motor_state)
        self.ctrl_lock = threading.Lock()
        self.publish_thread.daemon = True
        self.publish_thread.start()

        logger_mp.info("Initialize G1_29_ArmController OK!")

    def _subscribe_motor_state(self):
        while True:
            msg = self.lowstate_subscriber.Read()
            if msg is not None:
                lowstate = G1_29_LowState()
                lowstate.mode_machine = msg.mode_machine
                for id in range(G1_29_Num_Motors):
                    lowstate.motor_state[id].q  = msg.motor_state[id].q
                    lowstate.motor_state[id].dq = msg.motor_state[id].dq
                self.lowstate_buffer.SetData(lowstate)
                self.lowstate_sub_ready = True
            time.sleep(0.002)

    def clip_arm_q_target(self, target_q, velocity_limit):
        current_q = self.get_current_arm_waist_yaw_q()
        delta = target_q - current_q
        motion_scale = np.max(np.abs(delta)) / (velocity_limit * self.control_dt)
        cliped_q_target = current_q + delta / max(motion_scale, 1.0)
        return cliped_q_target

    def _ctrl_motor_state(self):
        while True:
            start_time = time.time()

            if not shared_flag_is_set(self.output_enabled_in):
                time.sleep(self.control_dt)
                continue

            with self.ctrl_lock:
                q_target     = self.q_target.copy()
                tauff_target = self.tauff_target.copy()

            if self.simulation_mode:
                cliped_q_target = q_target
            else:
                cliped_q_target = self.clip_arm_q_target(q_target, velocity_limit = self.arm_velocity_limit)
                    
            for idx, id in enumerate(G1_29_Arm_Waist_Yaw_JointIndex):
                self.msg.motor_cmd[id].q = cliped_q_target[idx]
                self.msg.motor_cmd[id].dq = 0
                self.msg.motor_cmd[id].tau = tauff_target[idx]

            self.msg.crc = self.crc.Crc(self.msg)
            self.lowcmd_publisher.Write(self.msg)

            current_time = time.time()
            all_t_elapsed = current_time - start_time
            sleep_time = max(0, (self.control_dt - all_t_elapsed))
            time.sleep(sleep_time)

    def ctrl_dual_arm(self, q_target, tauff_target):
        '''Set control target values q & tau of the left and right arm motors.'''
        q_arr = np.atleast_1d(q_target)

        if q_arr.shape[0] == 14:
            with self.ctrl_lock:
                self.q_target[:14] = q_arr[:14]
                self.tauff_target[:14] = tauff_target[:14]
        elif q_arr.shape[0] == 15:
            with self.ctrl_lock:
                self.q_target[:15] = q_arr[:15]
                self.tauff_target[:14] = tauff_target[:14]
        else:
            raise ValueError(f"Invalid q_target shape: {q_arr.shape}")

    def get_mode_machine(self):
        '''Return current dds mode machine.'''
        return self.lowstate_buffer.GetData().mode_machine
    
    def get_current_motor_q(self):
        '''Return current state q of all body motors.'''
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[id].q for id in G1_29_JointIndex])
    
    def get_current_dual_arm_q(self):
        '''Return current state q of the left and right arm motors.'''
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[id].q for id in G1_29_Arm_JointIndex])

    def get_current_waist_yaw_q(self):
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[id].q for id in G1_29_Waist_Yaw_JointIndex])
    
    def get_current_arm_waist_yaw_q(self):
        '''Return current state q of the left and right arm and waist yaw motors.'''
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[id].q for id in G1_29_Arm_Waist_Yaw_JointIndex])

    def get_current_dual_arm_dq(self):
        '''Return current state dq of the left and right arm motors.'''
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[id].dq for id in G1_29_Arm_JointIndex])

    def ctrl_dual_arm_go_home(self):
        '''Move both the left and right arms of the robot to their home position by setting the target joint angles (q) and torques (tau) to zero.
        First moves waist yaw to home position, then moves arms.'''
        logger_mp.info("[G1_29_ArmController] ctrl_dual_arm_go_home start...")
        tolerance = 0.05  # Tolerance threshold for joint angles to determine "close to zero"
        max_attempts = 100
        current_attempts = 0
        with self.ctrl_lock:
            self.q_target = np.zeros(15)
        while current_attempts < max_attempts:
            current_q = self.get_current_arm_waist_yaw_q()
            if np.all(np.abs(current_q) < tolerance):
                logger_mp.info("[G1_29_ArmController] Both arms and waist yaw have reached the home position.")
                break
            current_attempts += 1
            time.sleep(0.05)
        
        if current_attempts >= max_attempts:
            logger_mp.warning("[G1_29_ArmController] Arms and waist yaw did not reach home position within timeout.")

    def ctrl_dual_arm_go_ready(self, tolerance=0.1, timeout=8.0):
        """Move both arms and waist yaw to the lifecycle ready/zero pose."""
        logger_mp.info("[G1_29_ArmController] ctrl_dual_arm_go_ready start...")
        previous_velocity_limit = self.arm_velocity_limit
        self.arm_velocity_limit = min(previous_velocity_limit, G1_29_READY_VELOCITY_LIMIT)
        with self.ctrl_lock:
            self.q_target[:] = G1_29_READY_Q
            self.tauff_target[:] = 0.0

        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                current_q = self.get_current_arm_waist_yaw_q()
                if np.all(np.abs(current_q - G1_29_READY_Q) < tolerance):
                    logger_mp.info("[G1_29_ArmController] Ready pose reached.")
                    return True
                time.sleep(0.05)

            logger_mp.warning("[G1_29_ArmController] Ready pose was not reached within timeout.")
            return False
        finally:
            self.arm_velocity_limit = previous_velocity_limit

    def _Is_weak_motor(self, motor_index):
        weak_motors = [
            G1_29_JointIndex.kLeftAnklePitch.value,
            G1_29_JointIndex.kRightAnklePitch.value,
            # Left arm
            G1_29_JointIndex.kLeftShoulderPitch.value,
            G1_29_JointIndex.kLeftShoulderRoll.value,
            G1_29_JointIndex.kLeftShoulderYaw.value,
            G1_29_JointIndex.kLeftElbow.value,
            # Right arm
            G1_29_JointIndex.kRightShoulderPitch.value,
            G1_29_JointIndex.kRightShoulderRoll.value,
            G1_29_JointIndex.kRightShoulderYaw.value,
            G1_29_JointIndex.kRightElbow.value,

            # Waist yaw
            G1_29_Waist_Yaw_JointIndex.kWaistYaw.value,
        ]
        return motor_index.value in weak_motors
    
    def _Is_wrist_motor(self, motor_index):
        wrist_motors = [
            G1_29_JointIndex.kLeftWristRoll.value,
            G1_29_JointIndex.kLeftWristPitch.value,
            G1_29_JointIndex.kLeftWristyaw.value,
            G1_29_JointIndex.kRightWristRoll.value,
            G1_29_JointIndex.kRightWristPitch.value,
            G1_29_JointIndex.kRightWristYaw.value,
        ]
        return motor_index.value in wrist_motors

    def _Is_waist_yaw(self, motor_index):
        waist_motors = [
            G1_29_Waist_Yaw_JointIndex.kWaistYaw.value
        ]
        return motor_index.value in waist_motors
class G1_29_Arm_JointIndex(IntEnum):
    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitch = 20
    kLeftWristyaw = 21

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26
    kRightWristPitch = 27
    kRightWristYaw = 28

class G1_29_Waist_Yaw_JointIndex(IntEnum):
    kWaistYaw = 12

class G1_29_Arm_Waist_Yaw_JointIndex(IntEnum):
    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitch = 20
    kLeftWristyaw = 21

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26
    kRightWristPitch = 27
    kRightWristYaw = 28

    # Waist yaw
    kWaistYaw = 12
    
class G1_29_JointIndex(IntEnum):
    # Left leg
    kLeftHipPitch = 0
    kLeftHipRoll = 1
    kLeftHipYaw = 2
    kLeftKnee = 3
    kLeftAnklePitch = 4
    kLeftAnkleRoll = 5

    # Right leg
    kRightHipPitch = 6
    kRightHipRoll = 7
    kRightHipYaw = 8
    kRightKnee = 9
    kRightAnklePitch = 10
    kRightAnkleRoll = 11

    # Only yaw is a real motor on this lowstate/lowcmd path. Roll is unused and pitch is
    # now driven by its own motor on rt/waistpitchcmd, so both slots are kept purely to
    # keep the indices of the arm joints below correct.
    kWaistYaw = 12
    kWaistRoll = 13
    kWaistPitch = 14

    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitch = 20
    kLeftWristyaw = 21

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26
    kRightWristPitch = 27
    kRightWristYaw = 28
    
    # not used
    kNotUsedJoint0 = 29
    kNotUsedJoint1 = 30
    kNotUsedJoint2 = 31
    kNotUsedJoint3 = 32
    kNotUsedJoint4 = 33
    kNotUsedJoint5 = 34

class G1_29_Internal_Dex1_JointIndex(IntEnum):
    kLeftDex1_1 = 31
    kRightDex1_1 = 33

class G1_29_Arm_Internal_Dex1_Controller:
    GRIPPER_STEP_RAD = 0.18
    GRIPPER_LIMITS_RAD = (0.0, 5.4)

    def __init__(self, *, gripper_target=None, on_command=None, dual_gripper_data_lock=None,
                 dual_gripper_state_out=None, dual_gripper_action_out=None, simulation_mode=False,
                 output_enabled_in=None, gripper_kp=3.5, gripper_step_rad=GRIPPER_STEP_RAD,
                 on_state=None, arms_only=False, start_publisher=True, dex1=None):
        logger_mp.info("Initialize G1_29_Arm_Internal_Dex1_Controller...")

        self.on_state = on_state
        self.arms_only = arms_only
        self.publish_thread = None
        self.gripper_target = gripper_target
        self.on_command = on_command
        self.output_enabled_in = output_enabled_in
        self.dual_gripper_data_lock = dual_gripper_data_lock
        self.dual_gripper_state_out = dual_gripper_state_out
        self.dual_gripper_action_out = dual_gripper_action_out

        self.simulation_mode = simulation_mode

        self.left_index = G1_29_Internal_Dex1_JointIndex.kLeftDex1_1.value
        self.right_index = G1_29_Internal_Dex1_JointIndex.kRightDex1_1.value

        self.q_target = np.zeros(15)
        self.tauff_target = np.zeros(15)
        self.gripper_q_target = np.zeros(2)

        self.control_dt = 1.0 / 250.0
        self.arm_velocity_limit = 30.0
        self.running = True

        self.kp_high = 300.0
        self.kd_high = 3.0
        self.kp_low = 80.0
        self.kd_low = 3.0
        self.kp_wrist = 40.0
        self.kd_wrist = 1.5
        self.dex1 = dex1
        self.previous_grip = None
        self.gripper_kp = dex1.kp if dex1 else gripper_kp
        self.gripper_step_rad = dex1.step if dex1 else gripper_step_rad
        self.gripper_kd = dex1.kd if dex1 else 0.05

        self.smooth_filter = None if dex1 else make_grip_filter()

        self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Debug, hg_LowCmd)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber(kTopicLowState, hg_LowState)
        self.lowstate_subscriber.Init()
        self.lowstate_buffer = DataBuffer()
        self.lowstate_sub_ready = False

        self.subscribe_thread = threading.Thread(target=self._subscribe_motor_state)
        self.subscribe_thread.daemon = True
        self.subscribe_thread.start()

        try:
            wait_for_dds(lambda: self.lowstate_sub_ready, "G1_29_Arm_Internal_Dex1_Controller")
        except BaseException:
            self.close()
            raise

        self.crc = CRC()
        self.ctrl_lock = threading.Lock()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0
        self.msg.mode_machine = self.get_mode_machine()

        self.all_motor_q = self.get_current_motor_q()
        self.q_target[:] = self.get_current_arm_waist_yaw_q()
        self.gripper_q_target = self.get_current_dual_gripper_q()
        logger_mp.info(f"Current all body motor state q:\n{self.all_motor_q} \n")
        logger_mp.info(f"Current arm and waist yaw motor state q:\n{self.get_current_arm_waist_yaw_q()}\n")
        logger_mp.info(f"Current dual gripper q: {self.gripper_q_target}")

        arm_indices = set(member.value for member in G1_29_Arm_JointIndex)
        gripper_indices = {self.left_index, self.right_index}
        for id in G1_29_JointIndex:
            cmd = self.msg.motor_cmd[id]
            cmd.q = self.all_motor_q[id]
            cmd.dq = 0.0
            cmd.tau = 0.0
            if arms_only and id.value not in arm_indices | gripper_indices:
                cmd.mode = 0
                cmd.kp = cmd.kd = cmd.q = 0.0
            elif id.value in gripper_indices:
                cmd.mode = 1
                cmd.kp = self.gripper_kp
                cmd.kd = self.gripper_kd
            elif id.value >= G1_29_Body_Motors:
                cmd.mode = 0
                cmd.kp = 0.0
                cmd.kd = 0.0
            elif id.value in arm_indices:
                cmd.mode = 1
                cmd.kp = self.kp_wrist if self._Is_wrist_motor(id) else self.kp_low
                cmd.kd = self.kd_wrist if self._Is_wrist_motor(id) else self.kd_low
            else:
                cmd.mode = 1
                if self._Is_weak_motor(id):
                    if self._Is_waist_yaw(id):
                        cmd.kp = 100
                        cmd.kd = 2.0
                    else:
                        cmd.kp = self.kp_low
                        cmd.kd = self.kd_low
                else:
                    cmd.kp = self.kp_high
                    cmd.kd = self.kd_high

            # if id.value == G1_29_Waist_Yaw_JointIndex.kWaistYaw.value:
            #     self.q_target[-1] = cmd.q
            #     self.tauff_target[-1] = 0.0

        if self.on_command is not None:
            self.on_command(self.msg)

        if start_publisher:
            self.start_publisher()
        logger_mp.info("Initialize G1_29_Arm_Internal_Dex1_Controller OK!")

    def start_publisher(self, cycle=None):
        """Start exactly one control loop, optionally with a supervised cycle."""
        if self.publish_thread is not None or not self.running:
            raise RuntimeError("Controller already started or closed")
        self.publish_thread = threading.Thread(
            target=self._ctrl_motor_state, args=(cycle,), daemon=True)
        self.publish_thread.start()
        return self.publish_thread

    def close(self):
        self.running = False
        for worker in (self.publish_thread, self.subscribe_thread):
            if worker is not None and worker.is_alive() and worker is not threading.current_thread():
                worker.join(timeout=2)
        self.lowstate_subscriber.Close()
        self.lowcmd_publisher.Close()

    def _subscribe_motor_state(self):
        while self.running:
            msg = self.lowstate_subscriber.Read()
            if msg is not None:
                if self.on_state is not None:
                    self.on_state(msg)
                self.lowstate_buffer.SetData(msg)
                self.lowstate_sub_ready = True
            time.sleep(0.002)

    def _ctrl_motor_state(self, cycle=None):
        while self.running:
            start_time = time.time()

            if not shared_flag_is_set(self.output_enabled_in):
                self.previous_grip = None
                time.sleep(self.control_dt)
                continue
            if cycle is None:
                self.publish_once()
            else:
                cycle()

            sleep_time = max(0.0, self.control_dt - (time.time() - start_time))
            time.sleep(sleep_time)

    def publish_once(self, limit_command=None):
        """Shape one command and publish it after the optional final limits."""
        with self.ctrl_lock:
            q_target = self.q_target.copy()
            tauff_target = self.tauff_target.copy()
        if self.simulation_mode:
            cliped_q_target = q_target
        else:
            cliped_q_target = self.clip_arm_q_target(q_target, velocity_limit=self.arm_velocity_limit)

        gripper_state = self.get_current_dual_gripper_q()
        if self.gripper_target is not None:
            self.gripper_q_target = self.gripper_target(gripper_state, self.gripper_q_target)
        else:
            self.gripper_q_target = gripper_state
        if self.dex1 is not None:
            gripper_q_cmd = self.dex1.command(
                self.gripper_q_target, gripper_state, self.previous_grip, self.control_dt)
        else:
            gripper_q_cmd = grip_command(
                self.gripper_q_target, gripper_state, self.gripper_step_rad, self.smooth_filter)

        if limit_command is not None:
            cliped_q_target, tauff_target, gripper_q_cmd = limit_command(
                cliped_q_target, tauff_target, gripper_q_cmd)
        for idx, id in enumerate(G1_29_Arm_Waist_Yaw_JointIndex):
            if self.arms_only and idx == 14:
                continue
            self.msg.motor_cmd[id].q = cliped_q_target[idx]
            self.msg.motor_cmd[id].dq = 0.0
            self.msg.motor_cmd[id].tau = tauff_target[idx]

        for idx, id in enumerate((self.left_index, self.right_index)):
            self.msg.motor_cmd[id].mode = 1
            self.msg.motor_cmd[id].q = gripper_q_cmd[idx]
            self.msg.motor_cmd[id].dq = 0.0
            self.msg.motor_cmd[id].tau = 0.0
            self.msg.motor_cmd[id].kp = self.gripper_kp
            self.msg.motor_cmd[id].kd = self.gripper_kd

        if self.dual_gripper_state_out is not None and self.dual_gripper_action_out is not None:
            if self.dual_gripper_data_lock is not None:
                with self.dual_gripper_data_lock:
                    self.dual_gripper_state_out[:] = gripper_state
                    self.dual_gripper_action_out[:] = gripper_q_cmd
            else:
                self.dual_gripper_state_out[:] = gripper_state
                self.dual_gripper_action_out[:] = gripper_q_cmd

        self.msg.crc = self.crc.Crc(self.msg)
        if self.on_command is not None:
            self.on_command(self.msg)
        result = self.lowcmd_publisher.Write(self.msg)
        if result is not False:
            self.previous_grip = gripper_q_cmd.copy()
        return result

    def clip_arm_q_target(self, target_q, velocity_limit):
        current_q = self.get_current_arm_waist_yaw_q()
        delta = target_q - current_q
        if self.arms_only:
            delta[14] = 0.0
        motion_scale = np.max(np.abs(delta)) / (velocity_limit * self.control_dt)
        return current_q + delta / max(motion_scale, 1.0)

    def ctrl_dual_arm(self, q_target, tauff_target):
        q_arr = np.atleast_1d(q_target)

        with self.ctrl_lock:
            if q_arr.shape[0] == 14:
                self.q_target[:14] = q_arr[:14]
                self.tauff_target[:14] = tauff_target[:14]
            elif q_arr.shape[0] == 15:
                self.q_target[:15] = q_arr[:15]
                self.tauff_target[:14] = tauff_target[:14]
            else:
                raise ValueError(f"Invalid q_target shape: {q_arr.shape}")

    def get_mode_machine(self):
        return self.lowstate_buffer.GetData().mode_machine

    def get_current_motor_q(self):
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[id].q for id in G1_29_JointIndex])

    def get_current_dual_arm_q(self):
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[id].q for id in G1_29_Arm_JointIndex])

    def get_current_waist_yaw_q(self):
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[id].q for id in G1_29_Waist_Yaw_JointIndex])

    def get_current_arm_waist_yaw_q(self):
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[id].q for id in G1_29_Arm_Waist_Yaw_JointIndex])

    def get_current_dual_arm_dq(self):
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[id].dq for id in G1_29_Arm_JointIndex])

    def get_current_dual_gripper_q(self):
        data = self.lowstate_buffer.GetData()
        return np.array([data.motor_state[self.left_index].q, data.motor_state[self.right_index].q])

    def get_lowstate(self):
        """Return the latest DDS feedback for read-only inspection."""
        return self.lowstate_buffer.GetData()

    def ctrl_dual_arm_go_home(self):
        logger_mp.info("[G1_29_Arm_Internal_Dex1_Controller] ctrl_dual_arm_go_home start...")
        tolerance = 0.05
        max_attempts = 100
        current_attempts = 0
        with self.ctrl_lock:
            self.q_target = np.zeros(15)
        while current_attempts < max_attempts:
            current_q = self.get_current_arm_waist_yaw_q()
            if np.all(np.abs(current_q) < tolerance):
                logger_mp.info("[G1_29_Arm_Internal_Dex1_Controller] Both arms and waist yaw have reached the home position.")
                break
            current_attempts += 1
            time.sleep(0.05)
        if current_attempts >= max_attempts:
            logger_mp.warning("[G1_29_Arm_Internal_Dex1_Controller] Arms and waist yaw did not reach home position within timeout.")

    def ctrl_dual_arm_go_ready(self, tolerance=0.1, timeout=8.0):
        """Move both arms and waist yaw to the lifecycle ready/zero pose."""
        logger_mp.info("[G1_29_Arm_Internal_Dex1_Controller] ctrl_dual_arm_go_ready start...")
        previous_velocity_limit = self.arm_velocity_limit
        self.arm_velocity_limit = min(previous_velocity_limit, G1_29_READY_VELOCITY_LIMIT)
        with self.ctrl_lock:
            self.q_target[:] = G1_29_READY_Q
            self.tauff_target[:] = 0.0

        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                current_q = self.get_current_arm_waist_yaw_q()
                if np.all(np.abs(current_q - G1_29_READY_Q) < tolerance):
                    logger_mp.info("[G1_29_Arm_Internal_Dex1_Controller] Ready pose reached.")
                    return True
                time.sleep(0.05)

            logger_mp.warning("[G1_29_Arm_Internal_Dex1_Controller] Ready pose was not reached within timeout.")
            return False
        finally:
            self.arm_velocity_limit = previous_velocity_limit

    def _Is_weak_motor(self, motor_index):
        weak_motors = [
            G1_29_JointIndex.kLeftAnklePitch.value,
            G1_29_JointIndex.kRightAnklePitch.value,
            G1_29_JointIndex.kLeftShoulderPitch.value,
            G1_29_JointIndex.kLeftShoulderRoll.value,
            G1_29_JointIndex.kLeftShoulderYaw.value,
            G1_29_JointIndex.kLeftElbow.value,
            G1_29_JointIndex.kRightShoulderPitch.value,
            G1_29_JointIndex.kRightShoulderRoll.value,
            G1_29_JointIndex.kRightShoulderYaw.value,
            G1_29_JointIndex.kRightElbow.value,
            G1_29_Waist_Yaw_JointIndex.kWaistYaw.value,
        ]
        return motor_index.value in weak_motors

    def _Is_wrist_motor(self, motor_index):
        wrist_motors = [
            G1_29_JointIndex.kLeftWristRoll.value,
            G1_29_JointIndex.kLeftWristPitch.value,
            G1_29_JointIndex.kLeftWristyaw.value,
            G1_29_JointIndex.kRightWristRoll.value,
            G1_29_JointIndex.kRightWristPitch.value,
            G1_29_JointIndex.kRightWristYaw.value,
        ]
        return motor_index.value in wrist_motors

    def _Is_waist_yaw(self, motor_index):
        return motor_index.value in [G1_29_Waist_Yaw_JointIndex.kWaistYaw.value]
