#!/usr/bin/env bash
cd /home/saliteta/workspace/ANB
E=/home/saliteta/miniconda3/envs/nvdiffrec/bin/python
for m in StainedGlassLamp FlightHelmet ABeautifulGame; do
  echo "=== $m $(date +%T)"
  PYTHONPATH=/home/saliteta/workspace/ANB_uvtex_pkg /usr/bin/time -f "%e s %M KB" $E -I experiments/make_uv_atlas.py render_assets/meshes/$m.ply render_assets/uv/$m.npz --resolution 1000 2>&1 | tail -2
done
echo "=== atlases done $(date +%T)"
