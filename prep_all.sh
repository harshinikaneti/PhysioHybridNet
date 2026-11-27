set -e
cd "$(dirname "$0")"
python3 prep.py --data ./data --out ./cache
for n in em ma bw; do for s in 24 18 12 6 0 -6; do python3 prep.py --data ./data --out ./cache --noise $n --snr $s; done; done
python3 prep.py --data ./data --out ./cache --subject
for k in 5 15 20; do python3 prep.py --data ./data --out ./cache_K$k --local_k $k --only_train; done
echo PREP DONE
