"""run_v3.py -- local worker pool for jobs_v3.py.  Picks jobs from the front of the list, skips
jobs whose result exists or that another runner has claimed (claim file), resumes checkpoints.
Usage: python run_v3.py --workers 2 [--reverse]"""
import os, sys, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from jobs_v3 import JOBS
OUT = './results/runs_v3'; LOG = './results/logs_v3'
os.makedirs(OUT, exist_ok=True); os.makedirs(LOG, exist_ok=True)
DEADLINE = float(sys.argv[sys.argv.index('--deadline') + 1]) if '--deadline' in sys.argv else 1e12
t0 = time.time()
for f in os.listdir(OUT):                       # claims left by a stopped runner on this machine
    if f.endswith('.claim') and not os.path.exists(os.path.join(OUT, f[:-6] + '.ckpt.lock')): os.remove(os.path.join(OUT, f))
W = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 2
jobs = JOBS[::-1] if '--reverse' in sys.argv else JOBS
if '--exclude' in sys.argv:                     # regex of job names handled by another machine
    import re; rx = re.compile(sys.argv[sys.argv.index('--exclude') + 1])
    jobs = [j for j in jobs if not rx.search(j[0])]
def run(j):
    name, args = j
    claim = os.path.join(OUT, name + '.claim')
    if os.path.exists(os.path.join(OUT, name + '.json')): return name + ' (done)'
    try: fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError: return name + ' (claimed elsewhere)'
    left = DEADLINE - (time.time() - t0)
    if left < 300: os.remove(claim); return name + ' (no time left)'
    with open(os.path.join(LOG, name + '.log'), 'a') as f:
        r = subprocess.run([sys.executable, 'train.py', '--threads', '1', '--out', OUT, '--budget', str(int(left))] + args,
                           stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0 and os.path.exists(claim): os.remove(claim)   # paused or failed: free the job
    return f'{name} exit={r.returncode}'
with ThreadPoolExecutor(W) as ex:
    for r in ex.map(run, jobs): print(f'[{(time.time()-t0)/60:6.1f} min] {r}', flush=True)
print('ALL DONE', flush=True)
