#!/bin/bash
# Install the hand assets with the arm-mounting parts (Shadow forearm + wrist, Sharpa flange + wrist) on this server.
#   HF_TOKEN=<token> bash install_mount_assets.sh          (token only in the environment of this command, never stored)
# Downloads usd/*/*_mount from the private HF dataset Dexverse-CSI/cross-dex-hand-mount into
# $WS/assets/dexverse/robot_agents/ (next to the original assets, which are not touched) and links them into the code tree.
# Use: DEXVERSE_HAND_MOUNT=1 (simulator asset) together with XLVLA_WRIST_MOUNT=<.../wrist_pairs/mount_flange.json> (wrist origin).
set -e
WS=${WORKSPACE:-/workspace}; A=$WS/assets/dexverse/robot_agents; T=$WS/.tmp/hand_mount_dl
PY=${PYTHON:-$WS/envs/dexverse/lerobot/bin/python}
$PY - <<PYEOF
from huggingface_hub import snapshot_download
snapshot_download("Dexverse-CSI/cross-dex-hand-mount", repo_type="dataset", local_dir="$T", allow_patterns=["usd/*/*_mount/*"])
PYEOF
for d in $T/usd/*/*_mount; do h=$(basename $(dirname $d)); mkdir -p $A/$h; rm -rf $A/$h/$(basename $d); cp -r $d $A/$h/; echo "[mount] $A/$h/$(basename $d)"; done
rm -rf $T
WORKSPACE=$WS bash $WS/codes/_setup/link_assets.sh
