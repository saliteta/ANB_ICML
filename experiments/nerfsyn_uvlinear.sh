#!/usr/bin/env bash
# UV texture with plain bilinear lookup (field.tex_filter=linear, no mipmap), diffuse only, then
# white+black, full+object metrics at SSAA 1 and 2 (experiments/bg_ssaa_metrics.py).
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NS=/data/nerf_synthetic
for s in ${SCENES:-drums hotdog lego materials mic ship}; do
  N=nerfsyn_${s}_uvtex_linear
  [ -f output/$N/trained_field_best.pt ] && continue
  echo "=== $N train $(date +%T)"
  kanshader train --config "" paths.mesh=$PWD/render_assets/meshes/nerfsyn_$s.ply paths.scene_dir=$NS/$s \
      paths.white_bg=true paths.out_dir=output/$N optim.steps=30000 env.spec_mode=diffuse env.max_maps=1 \
      viewer.enabled=false field.kind=uvtex field.uv_atlas=$PWD/render_assets/uv/nerfsyn_$s.npz \
      field.tex_filter=linear > output/${N}_train.log 2>&1
  grep -a "steps in\|Error" output/${N}_train.log | tail -1
done
for q in 1 2; do
  for s in chair drums ficus hotdog lego materials mic ship; do
    r=output/nerfsyn_${s}_uvtex_linear
    for t in 1 2 3; do
      python -X faulthandler experiments/bg_ssaa_metrics.py $r --ssaa $q --csv output/bg_ssaa$q.csv ${BGM_FLAGS:-} \
          > output/bgm${q}_${s}_uvlin.log 2>&1 && break; echo "retry $r ssaa$q ($t)"; done
    grep -a "bgm\]" output/bgm${q}_${s}_uvlin.log || echo "FAIL $r ssaa$q"
  done
done
echo "=== uv linear done $(date +%T)"
