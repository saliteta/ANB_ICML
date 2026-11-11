#!/usr/bin/env bash
cd /home/saliteta/workspace/ANB
until grep -q "gltf queue done" output/gltf_queue.log; do sleep 60; done
source ~/miniconda3/etc/profile.d/conda.sh; set +u; conda activate kanshader
R=""; for m in StainedGlassLamp FlightHelmet ABeautifulGame; do for k in disks uvtex; do R="$R output/${m}_$k"; done; done
python experiments/masked_metrics.py $R --ssaa 2 --csv output/gltf_masked_ssaa2.csv 2>&1 | grep -aE "masked\]|Error|Traceback"
echo "=== masked done $(date +%T)"
