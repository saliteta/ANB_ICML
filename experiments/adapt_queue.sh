#!/usr/bin/env bash
# Adaptive-density experiments on ball (sequential, one GPU job at a time).
cd /home/saliteta/workspace/ANB
R=experiments/mip_run.sh
bash $R ball ball_adapt_w 30000 adapt.weight=true
bash $R ball ball_adapt_wpd 30000 capacity.n_disks=700000 adapt.weight=true adapt.prune=true \
    adapt.densify=true adapt.score=grad adapt.start=1000 adapt.every=1000 adapt.stop_frac=0.5 \
    adapt.split_frac=0.05 adapt.max_disks=1000000 adapt.prune_weight=0.05
echo "=== adapt queue done $(date +%T)"
