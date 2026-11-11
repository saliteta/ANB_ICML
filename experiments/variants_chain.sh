#!/usr/bin/env bash
# Spherical Beta (6 scenes) -> mip4 SSAA2 evals (5 remaining scenes) -> true split-sum (6 scenes)
cd /home/saliteta/workspace/ANB
bash experiments/sbeta_queue.sh > output/sbeta_queue.log 2>&1
SCENES='car coffee helmet teapot toaster' bash experiments/mip4_ssaa2.sh > output/mip4_ssaa2_rest.log 2>&1
bash experiments/splitsum_queue.sh > output/splitsum_queue.log 2>&1
echo "=== chain done $(date +%T)"
