#!/usr/bin/env bash
cd /home/saliteta/workspace/ANB
until grep -q "adapt queue done" output/adapt_queue.log; do sleep 30; done
bash experiments/mip_run.sh ball ball_adapt_red 30000 adapt.weight=true adapt.prune=true \
    adapt.prune_mode=both adapt.redund_tol=0.01 adapt.densify=true adapt.score=grad \
    adapt.start=1000 adapt.every=1000 adapt.stop_frac=0.5 adapt.split_frac=0.02 \
    adapt.max_disks=1000000 adapt.prune_weight=0.05
echo "=== adapt queue2 done $(date +%T)"
