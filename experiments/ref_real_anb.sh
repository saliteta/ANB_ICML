#!/usr/bin/env bash
# Original ANB (disks + KAN shader + adaptive env maps, config.py defaults) on Shiny Blender Real:
# mesh = cropped Ref-GS TSDF mesh with vertex normals projected from the original Ref-GS normal
# maps, GT = photos masked by that mesh, loss/eval only inside the mask (optim.loss_mask=true).
# usage: [EXTRA="env.res=512" TAG=_env512] ./experiments/ref_real_anb.sh
# Inputs: Ref-GS prep_masked_real.py, project_normals.py, then experiments/refgs_real_prep.py.
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include
# Same environment as the other ANB experiment scripts (compiled shader, expandable segments).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in ${SCENES:-sedan gardenspheres toycar}; do
  D=/home/saliteta/workspace/Ref-GS/data/ref_real_masked/$s/anb
  O=output/ref_real_masked${TAG:-}/$s
  echo "=== $s $(date +%T)"
  [ -f $O/eval_ssaa2/perview_evalfull.csv ] && { echo "  done already"; continue; }
  mkdir -p $O
  cat > $O.yaml <<YAML
paths:
  mesh: $D/mesh.ply
  scene_dir: $D
  partgraph: $D/partgraph.pkl
  out_dir: $O
  white_bg: false
optim:
  loss_mask: true
YAML
  kanshader train --config $O.yaml ${EXTRA} > $O/train.log 2>&1 || { echo "  train failed"; tail -5 $O/train.log; continue; }
  for k in 1 2; do
    kanshader eval $O $D --ssaa $k --out-dir $O/eval_ssaa$k > $O/eval_ssaa$k.log 2>&1
    grep -a "evalfull" $O/eval_ssaa$k.log | tail -1
  done
done
echo "=== all done $(date +%T)"
