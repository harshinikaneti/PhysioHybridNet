"""
analyze_v3.py -- analysis of the version_3 experiments (subject disjoint protocol DS1S -> DS2S)

Reads results/runs_v3/*.json and *_pred.npz (per beat probabilities of every run) and the cache
files, and writes results/summary_v3.json, paper/tables/*.tex, paper/numbers.tex and the figure
data in results/figure_data/*.json.  Nothing here trains or tunes a model.

Statistics
  * mean +- std over seeds (five seeds unless stated)
  * patient cluster bootstrap: B = 2000 resamples of the test records (= subjects) with
    replacement; in every resample the metric is computed for each seed from the summed per record
    confusion matrices and averaged over seeds.  95 % CI = 2.5 / 97.5 percentiles.  For a pair of
    models the same resampled records are used (paired bootstrap of the difference);
    p_boot = fraction of resamples in which the difference is <= 0.
SVDB measures use the classes N, S and V (23 F beats only): Se_c = TP_c / (all true c beats),
+P_c = TP_c / (beats of true class N, S or V predicted as c).
"""
import json, os, glob, re
import numpy as np

RUNS = './results/runs_v3'; CACHE = './cache'; RES = './results'; FIG = './results/figure_data'; PAPER = './results/paper'
CL = ['N', 'S', 'V', 'F']
MAIN = ['cnn', 'cnn_rr', 'cnn_lstm', 'cnn_trans', 'phn_g', 'phn_t']
LABEL = {'phn_t': 'PHN-T (proposed)', 'phn_g': 'PHN-G (proposed)', 'cnn_trans': 'CNN-Transformer', 'cnn_lstm': 'CNN-LSTM',
         'cnn_rr': 'CNN+RR', 'cnn': 'CNN', 'phn_t_nogate': 'Cross attention, no gate', 'cnn_trans_gate': 'Direct read out + gate'}
PAL = {'phn_t': [0.000, 0.447, 0.698], 'phn_g': [0.835, 0.369, 0.000], 'cnn_trans': [0.000, 0.620, 0.451],
       'cnn_lstm': [0.482, 0.196, 0.580], 'cnn_rr': [0.800, 0.475, 0.655], 'cnn': [0.350, 0.350, 0.350],
       'phn_t_nogate': [0.902, 0.624, 0.000], 'cnn_trans_gate': [0.337, 0.706, 0.914]}
MK = {'phn_t': 'o', 'phn_g': 's', 'cnn_trans': 'd', 'cnn_lstm': '^', 'cnn_rr': 'v', 'cnn': 'p', 'phn_t_nogate': '>', 'cnn_trans_gate': 'h'}
LS = {'phn_t': '-', 'phn_g': '--', 'cnn_trans': '-.', 'cnn_lstm': ':', 'cnn_rr': '-', 'cnn': '--', 'phn_t_nogate': '-.', 'cnn_trans_gate': ':'}
SEEDS = range(5)
B = int(os.environ.get("NBOOT", 2000))
os.makedirs(FIG, exist_ok=True); os.makedirs(os.path.join(PAPER, 'tables'), exist_ok=True)


# ----------------------------------------------------------------------------- metrics
def metrics(cm, nsv=False):
    cm = np.asarray(cm, float)
    if nsv:                                   # SVDB: rows N,S,V (all predictions kept), columns N,S,V
        rows = cm[:3]; tp = np.diag(cm)[:3]
        se = tp / np.maximum(rows.sum(1), 1); ppv = tp / np.maximum(rows[:, :3].sum(0), 1)
        f1 = np.where(se + ppv > 0, 2 * se * ppv / np.maximum(se + ppv, 1e-12), 0)
        n = rows.sum(); fp = rows[:, :3].sum(0) - tp; tn = n - rows.sum(1) - fp
        sp = tn / np.maximum(tn + fp, 1)
        return dict(acc=float(tp.sum() / n), se=se, ppv=ppv, f1=f1, sp=sp, fpr=1 - sp, nsv=float(f1.mean()))
    tp = np.diag(cm); row = cm.sum(1); col = cm.sum(0); n = cm.sum()
    se = np.where(row > 0, tp / np.maximum(row, 1), np.nan); ppv = np.where(col > 0, tp / np.maximum(col, 1), 0)
    f1 = np.where((row > 0) & (np.nan_to_num(se) + ppv > 0), 2 * np.nan_to_num(se) * ppv / np.maximum(np.nan_to_num(se) + ppv, 1e-12), 0)
    fp = col - tp; tn = n - row - fp; sp = tn / np.maximum(tn + fp, 1)
    return dict(acc=float(tp.sum() / n), se=se, ppv=ppv, f1=f1, sp=sp, fpr=1 - sp,
                macro=float(np.mean(f1[row > 0])), nsv=float(np.mean(f1[:3])))


def cm_records(P, Y, R, nrec):
    pr = P.argmax(1); out = np.zeros((nrec, 4, 4), np.int64)
    np.add.at(out, (R.astype(int), Y.astype(int), pr), 1)
    return out


def load_run(name):
    j = os.path.join(RUNS, name + '.json'); p = os.path.join(RUNS, name + '_pred.npz')
    if not (os.path.exists(j) and os.path.exists(p)): return None
    d = np.load(p)
    return dict(meta=json.load(open(j)), P2=d['P2'].astype(np.float32), Y2=d['Y2'], R2=d['R2'],
                P3=d['P3'].astype(np.float32), Y3=d['Y3'], R3=d['R3'])


def seeds(prefix):
    rs = [load_run(f'{prefix}_s{s}') for s in SEEDS]
    return [r for r in rs if r is not None]


NREC2 = len(np.load(os.path.join(CACHE, 'DS2S.npz'))['record_names'])
NREC3 = len(np.load(os.path.join(CACHE, 'SVDB.npz'))['record_names'])


def run_cms(rs):
    """per seed per record confusion matrices for DS2S (k2) and SVDB (k3)."""
    return (np.stack([cm_records(r['P2'], r['Y2'], r['R2'], NREC2) for r in rs]),
            np.stack([cm_records(r['P3'], r['Y3'], r['R3'], NREC3) for r in rs]))


KEYS = ['acc', 'macro', 'nsv', 'S_se', 'S_ppv', 'S_f1', 'V_f1', 'F_f1']
def scalar(m, k):
    if k in m: return m[k]
    c, q = k.split('_'); return float(m[q][CL.index(c)])


def agg(rs):
    k2, k3 = run_cms(rs)
    M2 = [metrics(c.sum(0)) for c in k2]; M3 = [metrics(c.sum(0), nsv=True) for c in k3]
    o = dict(n_seeds=len(rs), params=rs[0]['meta']['params'])
    for nm, M in [('DS2S', M2), ('SVDB', M3)]:
        D = {}
        for k in ['acc', 'macro', 'nsv'] if nm == 'DS2S' else ['acc', 'nsv']:
            v = np.array([m[k] for m in M]); D[k] = [float(v.mean()), float(v.std())]
        for k in ['se', 'ppv', 'f1', 'sp', 'fpr']:
            v = np.array([m[k] for m in M], float); D[k] = [np.nanmean(v, 0).tolist(), np.nanstd(v, 0).tolist()]
        o[nm] = D
    o['cm_DS2S_sum'] = k2.sum((0, 1)).tolist(); o['cm_SVDB_sum'] = k3.sum((0, 1)).tolist()
    return o, k2, k3


def boot_idx(nrec, seed=1234):
    rng = np.random.default_rng(seed)
    return rng.integers(0, nrec, size=(B, nrec))


IDX2, IDX3 = boot_idx(NREC2), boot_idx(NREC3, 4321)


def boot(k, idx, nsv=False, keys=KEYS):
    """k: (seeds, records, 4, 4) -> dict key -> (B,) values averaged over seeds."""
    out = {kk: np.zeros(B) for kk in keys}
    for b in range(B):
        cms = k[:, idx[b]].sum(1)
        ms = [metrics(c, nsv=nsv) for c in cms]
        for kk in keys:
            out[kk][b] = np.mean([scalar(m, kk) for m in ms])
    return out


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ----------------------------------------------------------------------------- beat context (isolated vs run S beats)
def prev_s_flags(split):
    """For every target beat of `split` (in evaluation order): True if the preceding annotated beat
    of the same record is an S beat (beat inside a supraventricular run)."""
    d = np.load(os.path.join(CACHE, split + '.npz'))
    lab, rec, val = d['label'], d['record'], d['valid']
    out = []
    for k in range(len(d['record_names'])):
        ii = np.where(rec == k)[0]; l = lab[ii]; t = val[ii] & (l < 4)
        prev = np.r_[False, l[:-1] == 1]
        out.append(prev[t])
    return np.concatenate(out)


def s_by_context(rs, flags, which):
    """S sensitivity on isolated S beats (previous beat not S) and on S beats inside runs."""
    out = {'isolated': [], 'run': []}
    for r in rs:
        Y, P = r['Y' + which], r['P' + which].argmax(1)
        s = Y == 1
        for nm, m in [('isolated', s & ~flags), ('run', s & flags)]:
            out[nm].append(float((P[m] == 1).mean()) if m.any() else float('nan'))
    n = {'isolated': int((rs[0]['Y' + which] == 1)[~flags].sum()), 'run': int(((rs[0]['Y' + which] == 1) & flags).sum())}
    return {k: [float(np.mean(v)), float(np.std(v))] for k, v in out.items()}, n


# ----------------------------------------------------------------------------- main
def main():
    S = {}; K2 = {}; K3 = {}
    groups = {m: f'S_{m}_L16' for m in MAIN + ['phn_t_nogate', 'cnn_trans_gate']}
    groups.update({'abl_norr': 'S_abl_norr_L16', 'abl_raw': 'S_phn_t_raw_L16', 'abl_ce': 'S_phn_t_ce_L16',
                   'L1': 'S_abl_noctx_L1', 'L4': 'S_phn_t_L4', 'L8': 'S_phn_t_L8', 'L32': 'S_phn_t_L32'})
    for k, pre in groups.items():
        rs = seeds(pre)
        if rs:
            S[k], K2[k], K3[k] = agg(rs)
            if k in MAIN + ['phn_t_nogate', 'cnn_trans_gate']:
                S[k]['_runs'] = rs                     # kept in memory only
    S['L16'] = S.get('phn_t')
    # ---- dependence on one patient: record 232 holds most DS2S S beats; S measures without it
    d2 = np.load(os.path.join(CACHE, 'DS2S.npz')); nm2 = [str(x) for x in d2['record_names']]
    m2 = d2['valid'] & (d2['label'] < 4)
    sc = {nm2[k]: int(((d2['record'] == k) & m2 & (d2['label'] == 1)).sum()) for k in range(len(nm2))}
    top = max(sc, key=sc.get); S['s_concentration'] = dict(record=top, n=sc[top], total=sum(sc.values()))
    kt = nm2.index(top)
    for k in list(K2):
        ms = [metrics(np.delete(c, kt, 0).sum(0)) for c in K2[k]]
        S[k]['DS2S_wo_' + top] = {q: [float(np.mean([m[q][1] for m in ms])), float(np.std([m[q][1] for m in ms]))] for q in ['se', 'ppv', 'f1']}
        S[k]['DS2S_wo_' + top]['nsv'] = [float(np.mean([m['nsv'] for m in ms])), float(np.std([m['nsv'] for m in ms]))]
    # ---- bootstrap CIs and paired differences against PHN-T
    BT2, BT3 = {}, {}
    for k in list(K2):
        if k in ('L16',): continue
        BT2[k] = boot(K2[k], IDX2); BT3[k] = boot(K3[k], IDX3, nsv=True, keys=['acc', 'nsv', 'S_se', 'S_ppv', 'S_f1'])
        S[k]['ci_DS2S'] = {kk: ci(v) for kk, v in BT2[k].items()}
        S[k]['ci_SVDB'] = {kk: ci(v) for kk, v in BT3[k].items()}
    if 'phn_t' in BT2:
        for k in BT2:
            if k == 'phn_t': continue
            S[k]['diff_vs_phn_t'] = {}
            for kk in ['macro', 'nsv', 'S_f1', 'S_se', 'S_ppv', 'acc']:
                d = BT2['phn_t'][kk] - BT2[k][kk]
                S[k]['diff_vs_phn_t']['DS2S_' + kk] = dict(mean=float(d.mean()), ci=ci(d), p_boot=float((d <= 0).mean()))
            for kk in ['nsv', 'S_f1', 'S_se']:
                d = BT3['phn_t'][kk] - BT3[k][kk]
                S[k]['diff_vs_phn_t']['SVDB_' + kk] = dict(mean=float(d.mean()), ci=ci(d), p_boot=float((d <= 0).mean()))
    # ---- 2x2 fusion ablation: effect of the gate given each read out, effect of cross attention given each gate setting
    if all(k in BT2 for k in ['cnn_trans', 'phn_t_nogate', 'cnn_trans_gate', 'phn_t']):
        F = {}
        for nm, a, b in [('xattn_without_gate', 'phn_t_nogate', 'cnn_trans'), ('xattn_with_gate', 'phn_t', 'cnn_trans_gate'),
                         ('gate_with_direct', 'cnn_trans_gate', 'cnn_trans'), ('gate_with_xattn', 'phn_t', 'phn_t_nogate')]:
            F[nm] = {}
            for kk in ['S_f1', 'nsv', 'macro']:
                d = BT2[a][kk] - BT2[b][kk]; F[nm]['DS2S_' + kk] = dict(mean=float(d.mean()), ci=ci(d), p_boot=float((d <= 0).mean()))
            for kk in ['S_f1', 'nsv']:
                d = BT3[a][kk] - BT3[b][kk]; F[nm]['SVDB_' + kk] = dict(mean=float(d.mean()), ci=ci(d), p_boot=float((d <= 0).mean()))
        S['fusion_2x2'] = F
    # ---- isolated vs run S beats
    f2, f3 = prev_s_flags('DS2S'), prev_s_flags('SVDB')
    ctx = {}
    for k in MAIN + ['phn_t_nogate', 'cnn_trans_gate']:
        if k in S and '_runs' in S[k]:
            a2, n2 = s_by_context(S[k]['_runs'], f2, '2'); a3, n3 = s_by_context(S[k]['_runs'], f3, '3')
            ctx[k] = dict(DS2S=a2, SVDB=a3); ctx['_n'] = dict(DS2S=n2, SVDB=n3)
    S['s_context'] = ctx
    # ---- prediction distribution (PHN-T): fraction of target beats assigned to each class
    if 'phn_t' in S:
        rs = S['phn_t']['_runs']
        S['pred_dist'] = dict(
            DS2S_true=np.bincount(rs[0]['Y2'].astype(int), minlength=4).tolist(),
            SVDB_true=np.bincount(rs[0]['Y3'].astype(int), minlength=4).tolist(),
            DS2S_pred=np.mean([np.bincount(r['P2'].argmax(1), minlength=4) for r in rs], 0).tolist(),
            SVDB_pred=np.mean([np.bincount(r['P3'].argmax(1), minlength=4) for r in rs], 0).tolist())
    # ---- cross validation inside DS1S (selection of L and K)
    cv = {}
    for f in sorted(glob.glob(os.path.join(RUNS, 'CV_*.json'))):
        nm = os.path.basename(f)[:-5]; m = re.match(r'CV_phn_t_L(\d+)_K(\d+)_f(\d)', nm)
        j = json.load(open(f)); cm = np.array(j['DS2']['cm'])
        cv.setdefault(f'L{m.group(1)}_K{m.group(2)}', {})[int(m.group(3))] = metrics(cm)['nsv']
    S['cv'] = {k: dict(folds=v, mean=float(np.mean(list(v.values()))), n=len(v)) for k, v in cv.items()}
    full = {k: v for k, v in S['cv'].items() if v['n'] == 3}
    if full:
        best = max(full, key=lambda k: full[k]['mean']); S['cv_selected'] = best
    # ---- learning curves of the main runs (monitored every 5 epochs; never used for selection)
    cur = {}
    for k in MAIN:
        if k in S:
            H = [r['meta']['history'] for r in S[k]['_runs']]
            loss = np.array([[h['loss'] for h in hh] for hh in H])
            ep = [h['epoch'] for h in H[0] if 'ds2_macro_f1' in h]
            f1 = np.array([[h['ds2_macro_f1'] for h in hh if 'ds2_macro_f1' in h] for hh in H])
            cur[k] = dict(loss=loss.mean(0).tolist(), ep_f1=ep, f1=f1.mean(0).tolist(), f1_sd=f1.std(0).tolist())
    S['curves'] = cur
    for k in list(S):
        if isinstance(S[k], dict): S[k].pop('_runs', None)
    S.pop('L16', None)
    json.dump(S, open(os.path.join(RES, 'summary_v3.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else o)
    print('summary_v3.json written:', [k for k in S])


if __name__ == '__main__':
    main()
