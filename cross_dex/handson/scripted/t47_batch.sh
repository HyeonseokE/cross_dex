#!/bin/bash
# Score a t47_aspire version on a seed set with P parallel Isaac processes; a process that dies (e.g. Kit startup hang ->
# watchdog) is restarted once on its unfinished seeds. Usage: t47_batch.sh <hand> <outdir> <procs> <seeds,comma> <episodes,comma> [program args...]
set -uo pipefail
HAND=$1; OUT=$2; P=$3; SEEDS=$4; EPS=$5; shift 5
HERE=$(cd "$(dirname "$0")" && pwd)
PY="${WORKSPACE:-/workspace}/envs/handson/physx/bin/python"
mkdir -p "$OUT"
IFS=, read -ra S <<< "$SEEDS"; IFS=, read -ra E <<< "$EPS"
run_proc() {   # $1 = proc index
  local p=$1 try ss ee sj ej; shift
  for try in 1 2 3; do
    [ -e "$OUT/STOP" ] && return    # asked to end (t47_aspire.py stops between layouts)
    ss=(); ee=()
    for ((i = p; i < ${#S[@]}; i += P)); do
      grep -qs "\"seed\": ${S[$i]}," "$OUT/p$p/results.jsonl" || { ss+=("${S[$i]}"); ee+=("${E[$i]}"); }
    done
    [ ${#ss[@]} -eq 0 ] && return
    sj=$(IFS=,; echo "${ss[*]}"); ej=$(IFS=,; echo "${ee[*]}")
    bash "$HERE/run.sh" t47_aspire.py --hand "$HAND" --out "$OUT/p$p" --seeds "$sj" --episodes "$ej" "$@" >> "$OUT/p$p.log" 2>&1
    rm -rf "$OUT/p$p/scene-cache"
    rm -f "$OUT/p$p"/*_IMPLEMENTATION.json "$OUT/p$p"/*_PARAMETERS.json   # written once per process (write_new)
  done
}
for ((p = 0; p < P; p++)); do run_proc $p "$@" & sleep 30; done
wait
rm -rf "$OUT"/p*/scene-cache
echo "T47 BATCH DONE $OUT"
