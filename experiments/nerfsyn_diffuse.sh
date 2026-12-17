#!/usr/bin/env bash
# Appearance-field ablation on NeRF-synthetic: 2D Gaussian disks (PoU / GMM) vs an nvdiffrec-style
# UV texture, DIFFUSE ONLY (env.spec_mode=diffuse: no KAN, no env map, no reflection) for both
# training and rendering. Same mesh, same budget (1M disks vs 1000^2 texels), same schedule.
#   meshes: render_assets/meshes/nerfsyn_<scene>.ply   (experiments/realtime/blender/export_nerfsyn.py)
#   atlas:  render_assets/uv/nerfsyn_<scene>.npz        (experiments/make_uv_atlas.py)
# usage: SCENES="lego chair" KINDS="disks uvtex" bash experiments/nerfsyn_diffuse.sh
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NS=/data/nerf_synthetic
STEPS=${STEPS:-30000}
for s in ${SCENES:-chair drums ficus hotdog lego materials mic ship}; do
  for kind in ${KINDS:-disks uvtex}; do
    N=nerfsyn_${s}_${kind}; OUT=output/$N
    X=""; [ $kind = uvtex ] && X="field.kind=uvtex field.uv_atlas=$PWD/render_assets/uv/nerfsyn_$s.npz"
    echo "=== [$N] train $(date +%T)"
    kanshader train --config "" paths.mesh=$PWD/render_assets/meshes/nerfsyn_$s.ply paths.scene_dir=$NS/$s \
        paths.white_bg=true paths.out_dir=$OUT optim.steps=$STEPS env.spec_mode=diffuse \
        env.max_maps=1 viewer.enabled=false $X > output/${N}_train.log 2>&1
    grep -a "steps in\|Error\|error:" output/${N}_train.log | tail -2
    echo "=== [$N] eval $(date +%T)"
    kanshader eval $OUT $NS/$s --ssaa 1 --save 12 --out-dir $OUT/eval_ssaa1 > output/${N}_eval.log 2>&1
    grep -a "evalfull" output/${N}_eval.log
  done
done
echo "=== nerfsyn diffuse ablation done $(date +%T)"
