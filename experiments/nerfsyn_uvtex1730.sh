#!/usr/bin/env bash
# Diffuse-only UV texture on NeRF-synthetic, 1730^2 texels (~3M, parameter parity with the 2D GMM),
# bilinear lookup (field.tex_filter=linear). xatlas atlas packed at resolution 1730.
# Metrics: white+black bg, full+object, SSAA 1 and 2 (experiments/bg_ssaa_metrics.py), into
# output/nerfsyn_uvtex1730_ssaa{1,2}.csv. Compare with nerfsyn_<s>_disks_aa0.8 in output/bg_ssaa{1,2}.csv.
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NS=/data/nerf_synthetic
R=${RES:-1730}
E=/home/saliteta/miniconda3/envs/nvdiffrec/bin/python
SCENES=${SCENES:-chair drums ficus hotdog lego materials mic ship}
for s in $SCENES; do
  A=render_assets/uv/nerfsyn_${s}_r$R.npz
  [ -f $A ] && continue
  echo "=== atlas $s $(date +%T)"
  PYTHONPATH=/home/saliteta/workspace/ANB_uvtex_pkg $E -I experiments/make_uv_atlas.py \
      render_assets/meshes/nerfsyn_$s.ply $A --resolution $R 2>&1 | tail -2
done
for s in $SCENES; do
  N=nerfsyn_${s}_uvtex${R}_linear
  echo "=== $N $(date +%T)"
  for try in 1 2; do
    [ -f output/$N/trained_field_best.pt ] && break
    kanshader train --config "" paths.mesh=$PWD/render_assets/meshes/nerfsyn_$s.ply paths.scene_dir=$NS/$s \
        paths.white_bg=true paths.out_dir=output/$N optim.steps=30000 env.spec_mode=diffuse env.max_maps=1 \
        viewer.enabled=false field.kind=uvtex field.tex_res=$R \
        field.uv_atlas=$PWD/render_assets/uv/nerfsyn_${s}_r$R.npz field.tex_filter=linear \
        > output/${N}_train.log 2>&1
  done
  grep -a "steps in\|uv texture\|Error" output/${N}_train.log | tail -n 2
  for q in 1 2; do
    for t in 1 2 3; do
      python -X faulthandler experiments/bg_ssaa_metrics.py output/$N --ssaa $q \
          --csv output/nerfsyn_uvtex${R}_ssaa$q.csv > output/${N}_bgm$q.log 2>&1 && break
      echo "retry $N ssaa$q ($t)"
    done
    grep -a "bgm\]" output/${N}_bgm$q.log || echo "FAIL $N ssaa$q"
  done
done
echo "=== nerfsyn uvtex$R done $(date +%T)"
