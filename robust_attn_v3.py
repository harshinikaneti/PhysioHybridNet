"""
robust_attn_v3.py -- noise robustness and attention / gate analysis for version_3
(subject disjoint protocol; models trained on DS1S, evaluated on DS2S with NSTDB noise).

Noise: em, ma, bw added at 24, 18, 12, 6, 0 and -6 dB (prep.py --noise ... then --subject).
For every model and every seed: overall accuracy, macro F1 (4 classes and N,S,V), per class
sensitivity and F1.  Reported as mean +- std over the five seeds.
Attention/gate: PHN-T cross attention profile per class and the mean gate value per class on
DS2S (five seeds); the gate of the 'direct read out + gate' variant for comparison.
Usage: python robust_attn_v3.py [--models phn_t,cnn_lstm,...] [--part i/n]
"""
import json, os, sys
import numpy as np
import torch
from model import build
from train import RecordSet, evaluate
from analyze_v3 import metrics

RUNS = './results/runs_v3'; CACHE = './cache'; RES = './results'
torch.set_num_threads(1)
NOISES = ['em', 'ma', 'bw']; SNRS = [24, 18, 12, 6, 0, -6]
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
MODELS = arg('--models', 'phn_t,phn_g,cnn_trans,cnn_lstm,cnn_rr,cnn,phn_t_nogate,cnn_trans_gate').split(',')


def nets(m):
    out = []
    for s in range(5):
        f = os.path.join(RUNS, f'S_{m}_L16_s{s}.pt')
        if os.path.exists(f):
            n = build(m, 16); n.load_state_dict(torch.load(f, map_location='cpu')); n.eval(); out.append(n)
    return out


def summarise(cms):
    M = [metrics(c) for c in cms]
    o = {}
    for k in ['acc', 'macro', 'nsv']:
        v = [m[k] for m in M]; o[k] = [float(np.mean(v)), float(np.std(v))]
    for k in ['se', 'f1']:
        v = np.array([np.nan_to_num(m[k]) for m in M]); o[k] = [v.mean(0).tolist(), v.std(0).tolist()]
    return o


def main():
    tr = RecordSet(os.path.join(CACHE, 'DS1S.npz'))
    part = arg('--part', None)
    out = os.path.join(RES, 'robust_v3' + (('_' + part.replace('/', 'of')) if part else '') + '.json')
    R = json.load(open(out)) if os.path.exists(out) else {}
    sets = [(nz, s) for nz in NOISES for s in SNRS]
    if part:
        i, n = map(int, part.split('/')); sets = sets[i::n]
    N = {m: nets(m) for m in MODELS}
    for nz, snr in sets:
        key = f'{nz}_{snr}'
        if all(key in R.get(m, {}) for m in MODELS): continue
        ds = RecordSet(os.path.join(CACHE, f'DS2S_{nz}_{snr}dB.npz'), tr.rr_mean, tr.rr_std)
        for m in MODELS:
            if not N[m] or key in R.get(m, {}): continue
            cms = [np.array(evaluate(n, ds, 'cpu')[0]['cm']) for n in N[m]]
            R.setdefault(m, {})[key] = summarise(cms)
        json.dump(R, open(out, 'w'), indent=1)
        print(key, {m: round(R[m][key]['macro'][0], 3) for m in MODELS if key in R.get(m, {})}, flush=True)
    if part: return
    # ---------------------------------------------------------------- attention / gate (PHN-T and variant C)
    te = RecordSet(os.path.join(CACHE, 'DS2S.npz'), tr.rr_mean, tr.rr_std)
    A = {}
    for m in ['phn_t', 'cnn_trans_gate']:
        prof = {c: [] for c in range(4)}; gate = {c: [] for c in range(4)}
        for net in nets(m):
            Ac = {c: [] for c in range(4)}; G = {c: [] for c in range(4)}
            with torch.no_grad():
                for rec in te.recs:
                    n = len(rec['y'])
                    net(rec['X'][None], rec['R'][None], torch.ones(1, n, dtype=torch.bool), return_attn=True)
                    a = net.last_attn[0].mean(0) if hasattr(net, 'last_attn') else None
                    g = net.last_gate[0].mean(-1)
                    for c in range(4):
                        mk = (rec['y'] == c).clone(); mk[:15] = False
                        if mk.any():
                            if a is not None: Ac[c].append(a[mk])
                            G[c].append(g[mk])
            for c in range(4):
                if Ac[c]: prof[c].append(torch.cat(Ac[c]).mean(0).flip(-1).numpy())
                gate[c].append(torch.cat(G[c]).numpy())
        A[m] = dict(gate_mean=[float(np.mean(np.concatenate(gate[c]))) for c in range(4)],
                    gate_std=[float(np.std(np.concatenate(gate[c]))) for c in range(4)],
                    gate_seed_means=[[float(x.mean()) for x in gate[c]] for c in range(4)])
        if prof[0]:
            A[m]['profile'] = {'NSVF'[c]: np.mean(prof[c], 0).tolist() for c in range(4)}
    R['attention_gate'] = A
    json.dump(R, open(out, 'w'), indent=1)
    print('gate PHN-T', A['phn_t']['gate_mean'])


if __name__ == '__main__':
    main()
