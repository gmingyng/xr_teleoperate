#!/usr/bin/env bash
# Run with the robot's tv environment activated. X/A reset the left/right arm.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec python teleop_hand_and_arm.py \
    --input-mode controller \
    --control-source controller \
    --display-mode pass-through \
    --arm G1_29 \
    --ee dex1_internal \
    --base-type legs \
    --network-interface eth0 \
    --img-server-ip 192.168.123.164 \
    --xr-deadman-s 0.3 \
    --record \
    --record-format lerobot_v3 \
    --task-dir "$HOME/g1d_dataset" \
    --headless \
    "$@"
