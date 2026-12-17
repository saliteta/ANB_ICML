#!/usr/bin/env bash
# Hard 0/1-alpha surface 2DGS (fixed-radius disks, first-in-order wins) on ball: depth vs fixed order.
cd /home/saliteta/workspace/ANB
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate kanshader
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include
s=${SCENE:-ball}
for o in fixed depth; do
  N=output/${s}_2dgs_sh0_hard_$o
  echo "=== $N $(date +%T)"
  [ -f $N/splats.pt ] || python experiments/surface_2dgs.py train --scene $s --sh-degree 0 --alpha hard \
      --order $o --out $N > ${N}_train.log 2>&1
  grep -a "evalfull\|Error" ${N}_train.log
  python experiments/surface_2dgs.py flicker --scene $s --sh-degree 0 --out $N --pou "" > ${N}_flicker.log 2>&1
  grep -a "\[flicker\]\|Error" ${N}_flicker.log | tail -n 2
done
echo "=== done $(date +%T)"
