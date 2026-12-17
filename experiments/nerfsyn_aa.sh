#!/usr/bin/env bash
# Footprint-prefiltered 2D GMM (field.aa_sigma) on NeRF-synthetic, diffuse only; object-only metrics.
# usage: SCENES="chair ficus" AAS="0.8 1.0" [EXTRA="capacity.kmax=32" TAG=_k32] bash experiments/nerfsyn_aa.sh
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NS=/data/nerf_synthetic
for s in ${SCENES:-chair ficus}; do
  for a in ${AAS:-0.5}; do
    N=nerfsyn_${s}_disks_aa$a${TAG:-}
    echo "=== $N $(date +%T)"
    kanshader train --config "" paths.mesh=$PWD/render_assets/meshes/nerfsyn_$s.ply paths.scene_dir=$NS/$s \
        paths.white_bg=true paths.out_dir=output/$N optim.steps=30000 env.spec_mode=diffuse \
        env.max_maps=1 viewer.enabled=false field.aa_sigma=$a ${EXTRA:-} > output/${N}_train.log 2>&1
    grep -a "steps in\|Error" output/${N}_train.log | tail -1
    python experiments/masked_metrics.py output/$N --ssaa 1 --csv output/masked_texfilter.csv 2>&1 \
        | grep -a "\[masked\]\|Error"
  done
done
echo "=== aa sweep done $(date +%T)"
