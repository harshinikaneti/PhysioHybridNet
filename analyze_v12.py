"""analyze_v12.py -- version_12: PHN-T with the frozen RR reference (prep.py --rr_ref frozen),
five seeds, compared with PHN-T (adaptive reference) on DS2S and SVDB.
Writes ./results/frozen_v12.json. Paired patient bootstrap as in analyze_v3.py."""
import json, os, numpy as np
import analyze_v3 as A

def load(prefix, runs):
    A.RUNS = runs
    return A.seeds(prefix)

base = load('S_phn_t_L16', './results/runs_v3')
frz = load('S_phn_t_frz_L16', './results/runs_v12')
assert len(base) == 5 and len(frz) == 5, (len(base), len(frz))
out = {}
ob, b2, b3 = A.agg(base); of, f2, f3 = A.agg(frz)
out['phn_t'] = {k: ob[k] for k in ['DS2S', 'SVDB']}; out['frz'] = {k: of[k] for k in ['DS2S', 'SVDB']}
fl2, fl3 = A.prev_s_flags('DS2S'), A.prev_s_flags('SVDB')
for nm, rs in [('phn_t', base), ('frz', frz)]:
    out[nm]['sctx_DS2S'] = A.s_by_context(rs, fl2, '2')[0]
    out[nm]['sctx_SVDB'] = A.s_by_context(rs, fl3, '3')[0]
keys = ['nsv', 'S_se', 'S_ppv', 'S_f1']
bb2 = A.boot(b2, A.IDX2, keys=keys); bf2 = A.boot(f2, A.IDX2, keys=keys)
bb3 = A.boot(b3, A.IDX3, nsv=True, keys=keys); bf3 = A.boot(f3, A.IDX3, nsv=True, keys=keys)
out['diff'] = {}
for nm, bb, bf in [('DS2S', bb2, bf2), ('SVDB', bb3, bf3)]:
    for k in keys:
        d = bf[k] - bb[k]
        out['diff'][f'{nm}_{k}'] = dict(ci=A.ci(d))
out['ci_frz'] = {f'{nm}_{k}': A.ci(b[k]) for nm, b in [('DS2S', bf2), ('SVDB', bf3)] for k in keys}
json.dump(out, open('./results/frozen_v12.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)[:3000])
