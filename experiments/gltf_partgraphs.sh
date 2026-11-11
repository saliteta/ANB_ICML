#!/usr/bin/env bash
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader
for m in StainedGlassLamp FlightHelmet ABeautifulGame; do
  echo "=== $m $(date +%T)"
  /usr/bin/time -f "%e s, %M KB" kanshader partgraph render_assets/meshes/$m.ply render_assets/partgraphs/$m.pkl 2>&1 | tail -3
done
echo "=== partgraphs done $(date +%T)"
