#!/usr/bin/env bash
# SSAA2 full-test-set eval of the true split-sum runs (output/splitsum_<scene>).
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in ${SCENES:-ball car coffee helmet teapot toaster}; do
  SD=$(grep -m1 'scene_dir:' output/${s}_full/config.yaml | awk '{print $2}')
  kanshader eval output/splitsum_$s $SD --ssaa 2 --save 0 --out-dir output/splitsum_$s/eval_ssaa2 \
      > output/splitsum_${s}_eval_ssaa2.log 2>&1
  echo "[$s] $(grep -aE 'evalfull|Traceback|Error' output/splitsum_${s}_eval_ssaa2.log | tail -1)"
done
echo "=== splitsum ssaa2 all done $(date +%T)"
