#!/usr/bin/env bash
# Diffuse-only field ablation (2D Gaussian disks vs 1000^2 UV texture) on the most geometrically
# complex glTF assets. Same protocol as nerfsyn_diffuse.sh: env.spec_mode=diffuse (no KAN, no env
# map, no reflection), 1M disks vs 1M texels, 30k steps, black background (RGBA renders).
#   scene: /home/saliteta/workspace/data/gltf/<m>   (experiments/prep_gltf_scene.py)
#   mesh:  render_assets/meshes/<m>.ply              (kanshader_export/export_mesh.py)
#   atlas: render_assets/uv/<m>.npz                  (experiments/make_uv_atlas.py)
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STEPS=${STEPS:-30000}
for m in ${SCENES:-ABeautifulGame CarConcept CommercialRefrigerator ToyCar ChronographWatch FlightHelmet}; do
  SD=/home/saliteta/workspace/data/gltf/$m
  for kind in ${KINDS:-disks uvtex}; do
    N=gltfdiff_${m}_${kind}; OUT=output/$N
    X=""; [ $kind = uvtex ] && X="field.kind=uvtex field.uv_atlas=$PWD/render_assets/uv/$m.npz"
    echo "=== [$N] train $(date +%T)"
    kanshader train --config "" paths.mesh=$PWD/render_assets/meshes/$m.ply paths.scene_dir=$SD \
        paths.white_bg=false paths.out_dir=$OUT optim.steps=$STEPS env.spec_mode=diffuse \
        env.max_maps=1 viewer.enabled=false $X > output/${N}_train.log 2>&1
    grep -a "steps in\|Error\|error:" output/${N}_train.log | tail -2
    echo "=== [$N] eval $(date +%T)"
    kanshader eval $OUT $SD --ssaa 1 --save 12 --out-dir $OUT/eval_ssaa1 > output/${N}_eval.log 2>&1
    grep -a "evalfull" output/${N}_eval.log
  done
done
echo "=== gltf diffuse ablation done $(date +%T)"
