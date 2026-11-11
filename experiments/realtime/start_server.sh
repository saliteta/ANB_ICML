#!/usr/bin/env bash
# Start the ANB render server with the 6 baked showcase objects (WSL). Then in Blender:
# Sidebar (N) > ANB > Start, with scene_showcase.blend open.
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader
export KANSHADER_MESH_CACHE=/home/saliteta/workspace/ANB/render_assets/mesh_cache   # tessellate once
export ANB_PROFILE=${ANB_PROFILE:-1}                                         # per-object timings
export KANSHADER_FIELD_CACHE=/home/saliteta/workspace/ANB/render_assets/field_cache # kNN + routing once
R=""
for t in USDShaderBallForGltf ChronographWatch AnisotropyBarnLamp ToyCar SunglassesKhronos DamagedHelmet; do
  [ -f output/multi_$t/trained_field_best.pt ] && R="$R output/multi_$t"
done
echo "objects:$R"
exec python experiments/realtime/anb_server.py $R --port ${PORT:-5577}
