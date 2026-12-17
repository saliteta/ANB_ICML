#!/usr/bin/env bash
# Draw-order ablation in OUR renderer (exact per-pixel visibility from the mesh raster): the same
# 1M on-mesh disks and the same K=16 candidates per fragment, diffuse only, combined by
#   pou   : normalized partition of unity (order-free)
#   fixed : alpha composite, opacity 1, one view-independent order (equal-depth ties -> fixed rank)
#   depth : alpha composite sorted by centre depth along the view ray (the 2DGS-style sort)
# then the flicker probe (experiments/flicker_runs.py) and the test-set eval.
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in ${SCENES:-ball car coffee helmet teapot toaster}; do
  runs=""
  for b in ${BLENDS:-pou fixed depth}; do
    N=order_${s}_$b; runs="$runs output/$N"
    echo "=== $N $(date +%T)"
    [ -f output/$N/trained_field_best.pt ] || kanshader train --config render_assets/configs/$s.yaml \
        paths.out_dir=output/$N optim.steps=30000 env.spec_mode=diffuse env.max_maps=1 \
        viewer.enabled=false field.blend=$b > output/${N}_train.log 2>&1
    grep -a "steps in\|Error" output/${N}_train.log | tail -1
    kanshader eval output/$N $(grep -a "scene_dir" render_assets/configs/$s.yaml | awk '{print $2}') \
        --ssaa 1 --save 0 --out-dir output/$N/eval_ssaa1 > output/${N}_eval.log 2>&1
    grep -a "evalfull" output/${N}_eval.log
  done
  python experiments/flicker_runs.py --scene $s $runs 2>&1 | grep -a "\[flicker\]\|Error"
done
echo "=== order ablation done $(date +%T)"
