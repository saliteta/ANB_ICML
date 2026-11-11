#!/usr/bin/env bash
# Retrain with the KNOWN environment: map 0 fixed to the aligned HDRI, part maps = HDRI + residual.
cd /home/saliteta/workspace/ANB
for s in ball car helmet teapot toaster; do
  bash experiments/mip_run.sh $s ${s}_envfix 30000 env.channels=3 env.res=256 env.mip_levels=6 \
      env.init_map=$PWD/env_maps/table/${s}_256.npy
done
echo "=== envfix queue done $(date +%T)"
