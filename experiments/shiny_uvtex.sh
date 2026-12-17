#!/usr/bin/env bash
# Diffuse-only UV texture on Shiny Blender, 1730^2 texels (~3M, parameter parity with the 2D GMM),
# bilinear lookup (field.tex_filter=linear). Eval SSAA 1 and 2; also PoU SH0 at SSAA 2 for comparison.
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=${RES:-1730}
for s in ${SCENES:-ball car coffee helmet teapot toaster}; do
  N=shiny_${s}_uvtex${R}_linear
  D=$(grep -a "scene_dir" render_assets/configs/$s.yaml | awk '{print $2}')
  echo "=== $N $(date +%T)"
  for try in 1 2; do
    [ -f output/$N/trained_field_best.pt ] && break
    kanshader train --config render_assets/configs/$s.yaml paths.out_dir=output/$N optim.steps=30000 \
        env.spec_mode=diffuse env.max_maps=1 viewer.enabled=false field.kind=uvtex field.tex_res=$R \
        field.uv_atlas=$PWD/render_assets/uv/shiny_${s}_r1730.npz field.tex_filter=linear \
        > output/${N}_train.log 2>&1
  done
  grep -a "steps in\|uv texture\|Error" output/${N}_train.log | tail -n 2
  for q in 1 2; do
    for try in 1 2 3; do
      kanshader eval output/$N $D --ssaa $q --save 0 --out-dir output/$N/eval_ssaa$q > output/${N}_eval$q.log 2>&1 && break
    done
    grep -a "evalfull" output/${N}_eval$q.log
  done
  P=order_${s}_pou
  for try in 1 2 3; do
    kanshader eval output/$P $D --ssaa 2 --save 0 --out-dir output/$P/eval_ssaa2 > output/${P}_eval2.log 2>&1 && break
  done
  echo "  pou sh0 $(grep -a evalfull output/${P}_eval2.log)"
done
echo "=== uvtex done $(date +%T)"
