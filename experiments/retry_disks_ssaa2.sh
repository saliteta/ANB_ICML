#!/usr/bin/env bash
# Retry normal-aware SSAA2 evals of the merged disk layouts that produced no score (intermittent
# crashes inside mesh subdivision), up to two attempts each.
set -uo pipefail
ANB=/home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader; set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KANSHADER_NORMAL_AWARE=1
cd $ANB
for s in coffee car helmet toaster teapot ball; do
  SCENE_DIR=$(grep -m1 'scene_dir:' output/${s}_full/config.yaml | awk '{print $2}')
  for r in 0.5 0.25 0.1 0.05 0.02; do
    RUN=output/compact/disk2_${s}_r$r
    grep -q evalfull $RUN.eval_ssaa2_na.log 2>/dev/null && continue
    for attempt in 1 2; do
      kanshader eval $RUN $SCENE_DIR --ssaa 2 --save 0 --out-dir $RUN/eval_ssaa2_na > $RUN.eval_ssaa2_na.log 2>&1 \
        && { echo "[disk3-ssaa2 $s r=$r] retry: $(grep -h evalfull $RUN.eval_ssaa2_na.log)"; break; }
      echo "=== [disk3-ssaa2 $s r=$r] retry $attempt FAILED"
    done
  done
done
echo "=== disks3-ssaa2 retry all done $(date +%T)"
