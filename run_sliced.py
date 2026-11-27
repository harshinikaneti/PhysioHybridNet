"""run_sliced.py -- advance up to W jobs of jobs_v3.py by at most --budget seconds each, then exit.
For hosts that only allow short shell sessions: call it
repeatedly; train.py checkpoints every job (model, optimiser, scheduler, all RNG states) and
resumes it exactly.  Finished results are copied to --publish.
Usage: python run_sliced.py --workers 4 --budget 150 --match '^CV_|_L(4|8|32)_s|noctx' --publish DIR"""
import os, re, sys, shutil, subprocess, time
from jobs_v3 import JOBS
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
OUT = arg('--out', './results/runs_v3'); LOG = './results/logs_v3'; PUB = arg('--publish', None)
W = int(arg('--workers', 4)); B = float(arg('--budget', 150)); rx = re.compile(arg('--match', '.'))
os.makedirs(OUT, exist_ok=True); os.makedirs(LOG, exist_ok=True)
todo = [j for j in JOBS if rx.search(j[0]) and not os.path.exists(os.path.join(OUT, j[0] + '.json'))]
todo.sort(key=lambda j: not os.path.exists(os.path.join(OUT, j[0] + '.ckpt')))     # in-progress jobs first
MAXFULL = int(arg('--max_full', W))             # memory: at most this many full-split (non-CV) jobs at once
pick = []
for j in todo:
    if len(pick) == W: break
    if not j[0].startswith('CV_') and sum(not p[0].startswith('CV_') for p in pick) >= MAXFULL: continue
    pick.append(j)
procs = []
for name, args in pick:
    f = open(os.path.join(LOG, name + '.log'), 'a')
    procs.append((name, subprocess.Popen([sys.executable, 'train.py', '--threads', '1', '--out', OUT, '--budget', str(B)] + args,
                                         stdout=f, stderr=subprocess.STDOUT)))
for name, p in procs:
    p.wait()
    done = os.path.exists(os.path.join(OUT, name + '.json'))
    if done and PUB:
        os.makedirs(PUB, exist_ok=True)
        for ext in ['.json', '.pt', '_pred.npz']:
            shutil.copy(os.path.join(OUT, name + ext), PUB)
        shutil.copy(os.path.join(LOG, name + '.log'), PUB)
    print(name, 'exit', p.returncode, 'DONE' if done else 'paused')
left = [j for j in JOBS if rx.search(j[0]) and not os.path.exists(os.path.join(OUT, j[0] + '.json'))]
print('remaining', len(left))
