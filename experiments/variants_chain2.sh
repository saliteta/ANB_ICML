#!/usr/bin/env bash
# mip4 SSAA2 evals (5 remaining) -> true split-sum (6) -> remaining Spherical Beta (4)
cd /home/saliteta/workspace/ANB
SCENES='car coffee helmet teapot toaster' bash experiments/mip4_ssaa2.sh > output/mip4_ssaa2_rest.log 2>&1
bash experiments/splitsum_queue.sh > output/splitsum_queue.log 2>&1
SCENES='coffee helmet teapot toaster' bash experiments/sbeta_queue.sh > output/sbeta_queue2.log 2>&1
echo "=== chain2 done $(date +%T)"
