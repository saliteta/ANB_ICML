#!/usr/bin/env bash
# disks vs UV texture on the glTF assets: env-only specular (fixed sundowner HDRI, exact AgX tone),
# learned opacity (2 depth-peeled layers + alpha loss), residual light from 10k. Sequential.
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader; set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C="env.channels=3 env.res=256 env.mip_levels=6 env.init_map=$PWD/env_maps/table/sundowner_256.npy env.spec_mode=mip_sum env.tone=lut env.tone_lut=$PWD/render_assets/tone/agx_lut.npy env.strength=1.0 env.residual_start=10000 optim.diffuse_boost=10 optim.diffuse_boost_steps=2000 alpha.enabled=true viewer.enabled=false"
for m in StainedGlassLamp FlightHelmet ABeautifulGame; do
  until [ -f render_assets/uv/$m.npz ]; do sleep 60; done
  for kind in disks uvtex; do
    N=${m}_${kind}; OUT=output/$N
    X=""; [ $kind = uvtex ] && X="field.kind=uvtex field.uv_atlas=$PWD/render_assets/uv/$m.npz"
    echo "=== [$N] train $(date +%T)"
    kanshader train --config output/${m}_base/config.yaml paths.out_dir=$OUT optim.steps=30000 $C $X > output/${N}_train.log 2>&1
    grep -a "steps in" output/${N}_train.log | tail -1
    SD=/home/saliteta/workspace/data/gltf/$m
    for ss in 1 2; do
      kanshader eval $OUT $SD --ssaa $ss --save 4 --out-dir $OUT/eval_ssaa$ss > output/${N}_eval_ssaa$ss.log 2>&1
      printf "[$N ssaa$ss] "; grep -a "evalfull" output/${N}_eval_ssaa$ss.log | tail -1
    done
    python experiments/decompose_light.py $OUT --views 0 12 25 37 > output/${N}_decomp.log 2>&1
    grep -aE "diffuse  |env spec|\|residual" output/${N}_decomp.log
    echo "=== [$N] done $(date +%T)"
  done
done
echo "=== gltf queue done $(date +%T)"
