#!/usr/bin/env bash
# Run with the robot's tv environment activated. X/A reset the left/right arm.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
network_interface=eth0
record_cmd=(
    python teleop_hand_and_arm.py
    --input-mode controller
    --control-source controller
    --display-mode pass-through
    --arm G1_29
    --ee dex1_internal
    --base-type legs
    --network-interface "$network_interface"
    --img-server-ip 192.168.123.164
    --xr-deadman-s 0.3
    --record
    --record-format lerobot_v3
    --task-dir "$HOME/g1d_dataset"
    --headless
    --continuous-reset-hold
    "$@"
)

sim=false
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case ${args[i]} in
        -h|--h|--he|--hel|--help) exec "${record_cmd[@]}" ;;
        --s|--si|--sim) sim=true ;;
        # Match argparse's accepted prefixes for --network-interface.
        --n*=*) network_interface=${args[i]#*=} ;;
        --n*) network_interface=${args[i+1]:-} ;;
        --) break ;;
    esac
done

exec python _record_with_reset.py "$sim" "$network_interface" "${record_cmd[@]}"
