# Empower 在线双策略采集原型

从仓库根目录运行。collect.py 是本目录独立维护的采集入口，基于 main 的 519b559。以下参数对应仓库已有的 G1-D 控制器采集配置。

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/tv/bin/python teleop/empower/collect.py \
      --input-mode controller --control-source both --display-mode pass-through \
      --arm G1_29 --ee dex1_internal --base-type legs --network-interface eth0 \
      --img-server-ip 192.168.123.164 --xr-deadman-s 0.3 --record \
      --record-format lerobot_v3 --task-dir ~/g1d_dataset --headless --empower shadow

shadow 只采集与学习。用 --empower assist 启用门控双臂输出。按原控制方式开始记录，键盘 1 成功保存，0 失败保存，v 切换人工接管和释放。丢弃沿用原手柄操作。两臂都在跟踪、头部图像新鲜且 XR 有效时，才采集学习样本。前五条有效的已标注轨迹只用人工动作。每次启动重新预热。

辅助策略以冻结的 DINOv2-S/14 CLS、14 维关节位置和速度、当前人工 IK 目标及上次最终指令为输入。Actor 给出归一化的关节增量建议。五个 Critic 对同一候选动作估值，门控随集成方差上升而减小，并限制每帧增益上升幅度。默认方差尺度为 0.05，可用 --empower-variance 调整。方差是启发式指标，需要结合任务校准。显式接管直接恢复人类指令；Critic 对人工动作和被否决建议分别使用 +1 和 -1 的代理 Q 监督。另有终止时的成功奖励。

减震策略输出作用于关节目标的平滑系数，奖励由实测关节加速度与跟踪误差构成。它控制位置指令，不提供外骨骼力矩反馈。两个 SAC 各自包含三层线性 Actor、五个三层线性 Critic、目标网络和自适应温度。优化采用 off-policy replay。轨迹标注后进队，默认每个 transition 为每个学习器提供 8 次更新预算。前五条作为演示池，后续进入在线池，两池各采样一半。视觉编码和训练在后台运行。退出时保存已完成的更新。

学习轨迹和策略位于 task-dir/task-name/empower/运行时间戳/。每条 npz 的 field0..9 依次为状态、下一状态、辅助动作、减震动作、成功奖励、减震奖励、终止标志、人工动作标志、被拒候选、否决标志。policies.pt 含两个策略的参数，不含优化器和 replay 恢复状态。

验证命令（无需 XR 或机器人）：

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ~/miniconda3/envs/tv/bin/python -m teleop.empower.smoke ~/.cache/empower/dinov2-small.pt

远端已缓存预训练权重及 112×112 TorchScript 编码器。重建可运行：

    ~/miniconda3/envs/unitree_lerobot/bin/python teleop/empower/export_encoder.py ~/.cache/empower/dinov2-small ~/.cache/empower/dinov2-small.pt
