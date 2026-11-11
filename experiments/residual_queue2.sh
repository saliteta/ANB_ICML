#!/usr/bin/env bash
# helmet + toaster: env-only specular (mip_sum) + residual from 10k, then decomposition + swap videos
cd /home/saliteta/workspace/ANB
T=$PWD/env_maps/table
C="env.channels=3 env.res=256 env.mip_levels=6 env.spec_mode=mip_sum env.residual_start=10000 optim.diffuse_boost=10 optim.diffuse_boost_steps=2000 optim.diag_every=2000 env.tone=srgb env.strength=1.5"
for s in helmet toaster; do
  bash experiments/mip_run.sh $s ${s}_mipres 30000 $C env.init_map=$T/${s}_256.npy
  (
    source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader
    python experiments/decompose_light.py output/${s}_mipres 2>&1 | grep -aE "share|diffuse  |env spec|residual  |\|residual|blur|Error|Traceback"
    others=""
    for e in car helmet teapot toaster; do [ $e != $s ] && others="$others $e=$T/${e}_256.npy"; done
    python experiments/env_swap_grid.py output/${s}_mipres output/${s}_mipres/env_swap ${s}=$T/${s}_256.npy $others \
        --video both --n 120 2>&1 | grep -aE "swap\]|Error|Traceback"
  )
  echo "=== [$s] analysis done $(date +%T)"
done
echo "=== residual queue2 done $(date +%T)"
