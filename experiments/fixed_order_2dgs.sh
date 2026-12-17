#!/usr/bin/env bash
# Draw-order ablation (appendix Theorem B4): mesh-bound 2DGS*, opaque splats (alpha = 1), DIFFUSE
# (SH degree 0), Shiny-Blender. depth = gsplat's per-view centre-depth sort; fixed = one
# view-independent rank, mesh depth test for occlusion. Then the flicker probe on both.
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include     # gsplat JIT needs cuda_runtime.h
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in ${SCENES:-ball car coffee helmet teapot toaster}; do
  for o in ${ORDERS:-depth fixed}; do
    N=${s}_2dgs_sh0_$o
    echo "=== $N $(date +%T)"
    [ -f output/$N/results.json ] || python experiments/surface_2dgs.py train --scene $s --out output/$N \
        --sh-degree 0 --order $o > output/${N}_train.log 2>&1
    grep -a "steps in\|evalfull\|Error" output/${N}_train.log | tail -3
    python experiments/surface_2dgs.py flicker --scene $s --out output/$N --sh-degree 0 --pou "" \
        > output/${N}_flicker.log 2>&1
    grep -a "\[flicker\] 2dgs\|Error" output/${N}_flicker.log
  done
done
echo "=== fixed-order ablation done $(date +%T)"
