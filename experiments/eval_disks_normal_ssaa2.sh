#!/usr/bin/env bash
# Re-evaluate the mass-conserving merged disk layouts (output/compact/disk2_*) with the normal-
# aware PoU (KANSHADER_NORMAL_AWARE=1) at SSAA2: no re-merge, render-time only. Writes
# <run>/eval_ssaa2_na and <run>.eval_ssaa2_na.log.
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
    [ -f $RUN/trained_field_best.pt ] || continue
    kanshader eval $RUN $SCENE_DIR --ssaa 2 --save 0 --out-dir $RUN/eval_ssaa2_na > $RUN.eval_ssaa2_na.log 2>&1 \
      || { echo "=== [disk3-ssaa2 $s r=$r] eval FAILED"; tail -3 $RUN.eval_ssaa2_na.log; continue; }
    echo "[disk3-ssaa2 $s r=$r] $(grep -h 'normal-aware' $RUN.eval_ssaa2_na.log | head -1 | sed 's/.*: //') $(grep -h evalfull $RUN.eval_ssaa2_na.log)"
  done
done

echo "=== disks3-ssaa2 all done $(date +%T)"
