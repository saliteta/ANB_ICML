#!/usr/bin/env bash
# 2D-GMM-only render + paint server (no KAN, no env map) for the Blender paint demo. Then in
# Blender: open/run blender/setup_paint_demo.py, Sidebar (N) > ANB > Start, then "Paint 2D GMM".
#   RUN=output/nerfsyn_hotdog_disks PORT=5577 bash experiments/realtime/start_gmm_server.sh
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader
export KANSHADER_MESH_CACHE=$PWD/render_assets/mesh_cache
export KANSHADER_FIELD_CACHE=$PWD/render_assets/field_cache
exec python experiments/realtime/gmm_server.py ${RUN:-output/nerfsyn_hotdog_disks} --port ${PORT:-5577}
