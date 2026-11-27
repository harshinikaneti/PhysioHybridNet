#!/bin/bash
# version_12: PHN-T with the frozen RR reference, five seeds, DS1S -> DS2S and SVDB
set -e
cd "$(dirname "$0")"
python3 prep.py --data ./data --out ./cache_frz --rr_ref frozen > ./results/prep_frz.log 2>&1
python3 prep.py --out ./cache_frz --subject >> ./results/prep_frz.log 2>&1
mkdir -p ./results/runs_v12
run() { python3 train.py --model phn_t --L 16 --epochs 60 --seed $1 --threads 1 --cache ./cache_frz \
  --train DS1S --test DS2S --ext SVDB --monitor 0 --out ./results/runs_v12 --tag S_phn_t_frz_L16_s$1 > ./results/runs_v12/S_phn_t_frz_L16_s$1.log 2>&1; }
run 0 & run 1 & wait
run 2 & run 3 & wait
run 4
echo DONE > ./results/runs_v12/DONE
