#!/usr/bin/env bash
# Spherical-Beta specular (env.spec_mode=sbeta, 9x9 taps, learnable latent env) on Shiny Blender,
# 30k steps each, same reference configs as the mip4 / full runs, SSAA1 full-test eval, then FPS.
cd /home/saliteta/workspace/ANB
for s in ${SCENES:-ball car coffee helmet teapot toaster}; do
  bash experiments/mip_run.sh $s sbeta_$s 30000 env.spec_mode=sbeta
  SD=$(grep -m1 'scene_dir:' output/${s}_full/config.yaml | awk '{print $2}')
  (source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader
   python -m kanshader.bench_fps output/sbeta_$s $SD > output/sbeta_${s}_fps.log 2>&1)
  grep -E "\[fps\] mean" output/sbeta_${s}_fps.log
done
echo "=== sbeta queue all done $(date +%T)"
