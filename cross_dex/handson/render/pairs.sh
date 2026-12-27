#!/bin/bash
# Render several sets in turn, block by block, so that all hands have the same episodes finished at any time.
# pairs.sh <author states> <out root> <n episodes> <block> <name>=<set root> [<name>=<set root> ...]   (EXTRA: more options)
A=$1; O=$2; N=$3; B=$4; shift 4
H=$(cd "$(dirname "$0")" && pwd)
for ((i = 0; i < N; i += B)); do
  for s in "$@"; do
    bash "$H/run.sh" render_dataset.py --out "$O/${s%%=*}" --author "$A" --root "${s#*=}" --episodes "$i-$((i + B - 1 < N ? i + B - 1 : N - 1))" --stream 1 ${EXTRA:-} || exit 1
  done
done
echo "PAIRS DONE $N"
