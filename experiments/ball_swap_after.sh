#!/usr/bin/env bash
cd /home/saliteta/workspace/ANB
until grep -q "\[ball_envfix\] done" output/envfix_queue.log; do sleep 30; done
source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader
T=env_maps/table
python experiments/env_swap_grid.py output/ball_envfix output/ball_envfix/env_swap \
    ball=$T/ball_256.npy car=$T/car_256.npy helmet=$T/helmet_256.npy \
    teapot=$T/teapot_256.npy toaster=$T/toaster_256.npy 2>&1 | grep -aE "swap|Error|Traceback"
echo "=== ball swap done $(date +%T)"
