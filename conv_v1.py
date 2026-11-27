"""
conv_v1.py -- conventional protocol (DS1 -> DS2) models of version_1/2, re-evaluated (version_3)

The 30 main models of version_1 (6 models x 5 seeds, trained on DS1) are evaluated
  (a) on DS2, which reproduces the version_1 numbers (check of the rebuilt cache and code), and
  (b) on DS2 without record 202, the one DS2 record whose subject also appears in DS1 (record 201).
No model is retrained here.  Output: results/conv_v1.json
"""
import json, os
import numpy as np
import torch
from model import build
from train import RecordSet, evaluate

RUNS = './results/runs'; CACHE = './cache'
torch.set_num_threads(1)
tr = RecordSet(os.path.join(CACHE, 'DS1.npz'))
ds2 = RecordSet(os.path.join(CACHE, 'DS2.npz'), tr.rr_mean, tr.rr_std)
names = [r['name'] for r in ds2.recs]
out = {}
for m in ['phn_t', 'phn_g', 'cnn_trans', 'cnn_lstm', 'cnn_rr', 'cnn']:
    for s in range(5):
        f = os.path.join(RUNS, f'{m}_L16_cbfocal_adaptive_s{s}.pt')
        if not os.path.exists(f): continue
        net = build(m, 16); net.load_state_dict(torch.load(f, map_location='cpu')); net.eval()
        mt, P, Y, R = evaluate(net, ds2, 'cpu')
        k202 = names.index('202')
        keep = R != k202
        cm_all = np.array(mt['cm'])
        cm_no202 = np.zeros((4, 4), np.int64); np.add.at(cm_no202, (Y[keep], P[keep].argmax(1)), 1)
        out.setdefault(m, []).append(dict(seed=s, cm_DS2=cm_all.tolist(), cm_DS2_no202=cm_no202.tolist()))
        print(m, s, 'DS2 macro %.4f' % mt['macro_f1'], flush=True)
json.dump(out, open('./results/conv_v1.json', 'w'), indent=1)
