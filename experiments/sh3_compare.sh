#!/usr/bin/env bash
# SH-degree-3 colour for all three: PoU disks (our renderer, field.sh_degree=3) vs surface 2DGS
# (gsplat, soft alpha, opacity 1) with centre-depth sort and with the fixed draw order.
# Two queues in parallel: QUEUE=pou | QUEUE=gs.
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include
for s in ${SCENES:-ball car coffee helmet teapot toaster}; do
  if [ "$QUEUE" = pou ]; then
    N=order_${s}_pou_sh3
    echo "=== $N $(date +%T)"
    for try in 1 2; do
      [ -f output/$N/trained_field_best.pt ] && break
      kanshader train --config render_assets/configs/$s.yaml paths.out_dir=output/$N optim.steps=30000 \
          env.spec_mode=diffuse env.max_maps=1 viewer.enabled=false field.sh_degree=3 > output/${N}_train.log 2>&1
    done
    grep -a "steps in\|Error" output/${N}_train.log | tail -n 1
    kanshader eval output/$N $(grep -a "scene_dir" render_assets/configs/$s.yaml | awk '{print $2}') \
        --ssaa 1 --save 0 --out-dir output/$N/eval_ssaa1 > output/${N}_eval.log 2>&1
    grep -a "evalfull" output/${N}_eval.log
    python experiments/flicker_runs.py --scene $s output/$N 2>&1 | grep -a "\[flicker\]\|Error"
  else
    for o in depth fixed; do
      N=${s}_2dgs_sh3_$o
      echo "=== $N $(date +%T)"
      for try in 1 2; do
        [ -f output/$N/splats.pt ] && break
        python experiments/surface_2dgs.py train --scene $s --sh-degree 3 --order $o --out output/$N \
            > output/${N}_train.log 2>&1
      done
      grep -a "evalfull ssaa=1\|Error" output/${N}_train.log
      python experiments/surface_2dgs.py flicker --scene $s --sh-degree 3 --out output/$N --pou "" \
          > output/${N}_flicker.log 2>&1
      grep -a "2dgs: per\|Error" output/${N}_flicker.log | tail -n 1
    done
  fi
done
echo "=== $QUEUE done $(date +%T)"
