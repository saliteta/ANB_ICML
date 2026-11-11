#!/usr/bin/env bash
# Shader ball with hybrid refraction, after the multi queue (and its glTF masked metrics) finish.
cd /home/saliteta/workspace/ANB
until grep -q "masked done" output/multi_queue.log; do sleep 60; done
source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader; set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=multi_USDShaderBallForGltf; OUT=output/$N; SD=/home/saliteta/workspace/data/multi/USDShaderBallForGltf
A="alpha.enabled=true alpha.mode=material alpha.face_opacity=$PWD/render_assets/meshes/${N}_face_opacity.npy alpha.refract=true"
echo "=== [$N] train $(date +%T) (refract)"
kanshader train --config output/${N}_base/config.yaml paths.out_dir=$OUT viewer.enabled=false $A > output/${N}_train.log 2>&1
grep -a "steps in" output/${N}_train.log | tail -1
for ss in 1 2; do
  kanshader eval $OUT $SD --ssaa $ss --save 4 --out-dir $OUT/eval_ssaa$ss > output/${N}_eval_ssaa$ss.log 2>&1
  printf "[$N ssaa$ss] "; grep -a "evalfull" output/${N}_eval_ssaa$ss.log | tail -1
done
echo "=== [$N] done $(date +%T)"
