#!/usr/bin/env bash
# Disk-field compaction sweep: manifold-NanoGS simplify (mass-conserving amplitude, the default) of each <scene>_full run at several keep
# ratios, then the full-test-set eval at SSAA1. Outputs: output/compact/disk_<scene>_r<ratio>/
set -uo pipefail
ANB=/home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader; set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $ANB
for s in car coffee helmet toaster teapot ball; do
  SCENE_DIR=$(grep -m1 'scene_dir:' output/${s}_full/config.yaml | awk '{print $2}')
  for r in 0.5 0.25 0.1 0.05 0.02; do
    OUT=output/compact/disk2_${s}_r$r
    echo "=== [disk2 $s r=$r] simplify $(date +%T)"
    kanshader simplify output/${s}_full --ratio $r --out-dir $OUT > $OUT.simplify.log 2>&1 \
      || { echo "=== [disk2 $s r=$r] simplify FAILED"; continue; }
    grep -E "^\[simplify\] [0-9,]+ -> " $OUT.simplify.log
    kanshader eval $OUT $SCENE_DIR --ssaa 1 --save 0 --out-dir $OUT/eval_ssaa1 > $OUT.eval.log 2>&1 \
      || { echo "=== [disk2 $s r=$r] eval FAILED"; continue; }
    echo "[disk2 $s r=$r] $(grep -h evalfull $OUT.eval.log)"
  done
done
echo "=== disks2 all done $(date +%T)"
