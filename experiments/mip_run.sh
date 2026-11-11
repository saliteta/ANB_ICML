#!/usr/bin/env bash
# One kanshader run (train + full-test-set eval at SSAA1) for the env-mip experiments.
# usage: mip_run.sh <scene> <run_name> <steps> [KEY=VALUE overrides ...]
# Paths/background come from the scene's reference run output/<scene>_full/config.yaml, so every
# run differs from that reference only in the overrides passed here.
set -euo pipefail
SCENE=$1; NAME=$2; STEPS=$3; shift 3
ANB=/home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader; set -u   # conda hooks reference unset vars
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $ANB
REF=output/${SCENE}_full/config.yaml
SCENE_DIR=$(grep -m1 'scene_dir:' $REF | awk '{print $2}')
OUT=output/$NAME
echo "=== [$NAME] train $(date +%T) steps=$STEPS $*"
kanshader train --config $REF paths.out_dir=$OUT optim.steps=$STEPS viewer.enabled=false "$@" \
    > output/${NAME}_train.log 2>&1
grep -E "steps in" output/${NAME}_train.log || true
echo "=== [$NAME] eval $(date +%T)"
kanshader eval $OUT $SCENE_DIR --ssaa 1 --save 0 --out-dir $OUT/eval_ssaa1 \
    > output/${NAME}_eval.log 2>&1
grep -E "evalfull" output/${NAME}_eval.log
echo "=== [$NAME] done $(date +%T)"
