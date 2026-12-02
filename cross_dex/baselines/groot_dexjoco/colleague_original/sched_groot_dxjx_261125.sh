#!/bin/bash
# GR00T N1.7 full FT on DexJoCo-X, GPU 4-7 (global batch 256 = 64 x 4), steps matched to the pi0.5 runs (30k, 60k).
# Order: single 30k -> bimanual 30k -> single 60k -> bimanual 60k (both 30k results first). Each run starts from the base.
W=$HOME/workspace/GR00T; cd $W
log() { echo "[$(date '+%F %T')] $*" >> $W/logs/sched_groot_dxjx.log; }
for job in ${JOBS:-single:30000 bimanual:30000 single:60000 bimanual:60000}; do
  g=${job%%:*}; s=${job##*:}; k=$((s / 1000))k
  OUT=$W/runs/groot_n17_dxjx_${g}_${k}_261125
  log "launching groot dxjx $g $k on GPU 4,5,6,7 (global batch 256, lr 5e-5) -> $OUT"
  CUDA_VISIBLE_DEVICES=4,5,6,7 NPROC=4 PORT=29630 ./run_groot_dxjx.sh $g $OUT $s > $W/logs/train_groot_dxjx_${g}_${k}_261125.log 2>&1
  rc=$?
  if [ -d $OUT/checkpoint-$s ]; then log "GROOT_DXJX_DONE $g $k rc=$rc"; else log "GROOT_DXJX_FAILED $g $k rc=$rc"; fi
done
log "GROOT_DXJX_SCHED_END"
