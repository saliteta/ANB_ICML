#!/usr/bin/env bash
# env-only specular (mip_sum) + residual light from step 10k
cd /home/saliteta/workspace/ANB
C="env.channels=3 env.res=256 env.mip_levels=6 env.spec_mode=mip_sum env.residual_start=10000 optim.diffuse_boost=10 optim.diffuse_boost_steps=2000 optim.diag_every=2000"
bash experiments/mip_run.sh car car_mipres 30000 $C env.init_map=$PWD/env_maps/table/car_256.npy env.tone=srgb env.strength=1.5
bash experiments/mip_run.sh ball ball_mipres 30000 $C env.init_map=$PWD/env_maps/table/ball_256.npy env.tone=learned
echo "=== residual queue done $(date +%T)"
