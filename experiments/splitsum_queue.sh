#!/usr/bin/env bash
# TRUE split-sum (env.spec_mode=splitsum: nvdiffrec prefiltered cubemap mips + BRDF LUT, per-part
# learned cubemaps, per-disk occlusion/roughness/metallic, no KAN) on Shiny Blender, 30k steps,
# SSAA1 full-test eval, then FPS.
cd /home/saliteta/workspace/ANB
for s in ${SCENES:-ball car coffee helmet teapot toaster}; do
  bash experiments/mip_run.sh $s splitsum_$s 30000 env.spec_mode=splitsum
  SD=$(grep -m1 'scene_dir:' output/${s}_full/config.yaml | awk '{print $2}')
  (source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader
   python -m kanshader.bench_fps output/splitsum_$s $SD > output/splitsum_${s}_fps.log 2>&1)
  grep -E "\[fps\] mean" output/splitsum_${s}_fps.log
done
echo "=== splitsum queue all done $(date +%T)"
