#!/usr/bin/env bash
# Bake each scene object with the ORIGINAL ANB shader (learned latent env maps), then eval.
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader; set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for t in ChronographWatch AnisotropyBarnLamp ToyCar SunglassesKhronos DamagedHelmet; do
  N=multi_$t; OUT=output/$N; SD=/home/saliteta/workspace/data/multi/$t
  [ -f render_assets/partgraphs/$N.pkl ] || kanshader partgraph render_assets/meshes/$N.ply render_assets/partgraphs/$N.pkl 2>&1 | grep partgraph
  echo "=== [$N] train $(date +%T)"
  OP=render_assets/meshes/${N}_face_opacity.npy
  A=""
  if python -c "import numpy as np,sys; sys.exit(0 if (np.load('$OP')<0.999).any() else 1)"; then
    A="alpha.enabled=true alpha.mode=material alpha.face_opacity=$PWD/$OP alpha.refract=true"
  fi
  echo "    alpha: ${A:-none}"
  kanshader train --config output/${N}_base/config.yaml paths.out_dir=$OUT viewer.enabled=false $A > output/${N}_train.log 2>&1
  grep -a "steps in" output/${N}_train.log | tail -1
  for ss in 1 2; do
    kanshader eval $OUT $SD --ssaa $ss --save 4 --out-dir $OUT/eval_ssaa$ss > output/${N}_eval_ssaa$ss.log 2>&1
    printf "[$N ssaa$ss] "; grep -a "evalfull" output/${N}_eval_ssaa$ss.log | tail -1
  done
  echo "=== [$N] done $(date +%T)"
done
echo "=== multi queue done $(date +%T)"
R=""; for m in StainedGlassLamp FlightHelmet ABeautifulGame; do for k in disks uvtex; do R="$R output/${m}_$k"; done; done
rm -f output/gltf_masked_ssaa2.csv
python experiments/masked_metrics.py $R --ssaa 2 --csv output/gltf_masked_ssaa2.csv 2>&1 | grep -aE "masked\]|Error|Traceback"
echo "=== masked done $(date +%T)"
