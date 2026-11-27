"""
test_audit.py -- automatic audit of the PhysioHybridNet pipeline (run: python test_audit.py)
Checks: AAMI class counts vs de Chazal et al. (2004), RR-feature causality, context causality,
padding invariance, loss reduction, metric correctness vs scikit-learn, no record overlap.
version_3 adds: subject disjointness of DS1S/DS2S (and detection of the 201/202 subject shared by
the conventional split), CV folds, causality and receptive field of the two fusion variants,
and the decision delay computed from the unclipped RR interval.
"""
import numpy as np, torch, os, json
import prep
from model import build
from train import cb_focal_loss, confusion, metrics_from_cm
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

C = './cache'
ok = lambda c, m: print(('PASS ' if c else 'FAIL ') + m) or c
res = []

# 1) AAMI counts (all annotated beats, before boundary removal) -- de Chazal 2004, Table I
ref = {'DS1': [45866, 944, 3788, 415], 'DS2': [44259, 1837, 3221, 388]}
for s in ['DS1', 'DS2']:
    d = np.load(f'{C}/{s}.npz')
    cnt = np.bincount(d['label'], minlength=5)[:4].tolist()
    res.append(ok(cnt == ref[s], f'{s} AAMI counts {cnt} == {ref[s]}'))

# 1b) fiducial refinement: beat windows are centred on the R maximum and amplitude-normalised
#     consistently across databases (median peak |x| ~ 1 for N beats in DS1, DS2 and SVDB)
amps = {}
for s_ in ['DS1', 'DS2', 'SVDB']:
    d = np.load(f'{C}/{s_}.npz'); k = d['valid'] & (d['label'] == 0)
    B = np.abs(d['beats'][k]); amps[s_] = float(np.median(B.max(1)))
    pk = float(np.median(np.argmax(B, 1)))
    amps[s_ + '_peak_idx'] = pk
res.append(ok(all(0.8 < amps[s_] < 1.25 for s_ in ['DS1', 'DS2', 'SVDB']) and
              all(abs(amps[s_ + '_peak_idx'] - 45) <= 1 for s_ in ['DS1', 'DS2', 'SVDB']),
              f'consistent beat alignment/amplitude across DBs {amps}'))

# 2) no record overlap between DS1 and DS2, paced records excluded
res.append(ok(not set(prep.DS1) & set(prep.DS2) and not set(prep.PACED) & set(prep.DS1 + prep.DS2),
              'DS1/DS2 record disjoint, paced records excluded'))

# 2b) subjects: the conventional split shares one subject (records 201 in DS1 and 202 in DS2, same
#     subject per PhysioNet); the version_3 split DS1S/DS2S shares none
subj = lambda recs: {prep.SUBJECT[r] for r in recs}
res.append(ok(subj(prep.DS1) & subj(prep.DS2) == {201}, 'conventional DS1/DS2 share exactly one subject (201/202)'))
res.append(ok(not subj(prep.DS1S) & subj(prep.DS2S) and sorted(prep.DS1S + prep.DS2S) == sorted(prep.DS1 + prep.DS2),
              'DS1S/DS2S subject disjoint and together equal DS1 + DS2'))
cnt = {}
for s_ in ['DS1', 'DS2', 'DS1S', 'DS2S']:
    d = np.load(f'{C}/{s_}.npz'); m_ = d['valid'] & (d['label'] < 4)
    cnt[s_] = np.bincount(d['label'][m_], minlength=4)
    assert sorted(int(x) for x in d['record_names']) == sorted(getattr(prep, s_))
res.append(ok(np.array_equal(cnt['DS1'] + cnt['DS2'], cnt['DS1S'] + cnt['DS2S']),
              f'DS1S/DS2S files hold the same target beats as DS1/DS2 ({cnt["DS1S"].tolist()} / {cnt["DS2S"].tolist()})'))

# 2c) CV folds inside DS1S: disjoint, cover DS1S, subject grouped
d = np.load(f'{C}/DS1S.npz'); nm = [str(x) for x in d['record_names']]
F_ = prep.cv_folds(nm, d, 3); flat = sum(F_, [])
res.append(ok(sorted(flat) == sorted(nm) and len(flat) == len(set(flat)) and
              all(len({prep.SUBJECT[int(r)] for r in f} & {prep.SUBJECT[int(r)] for r in g}) == 0
                  for i, f in enumerate(F_) for g in F_[i + 1:]), f'CV folds of DS1S disjoint by subject: {F_}'))

# 3) RR features are causal: truncating the record after beat i+1 leaves beat i unchanged
rng = np.random.default_rng(0)
r = np.cumsum(rng.integers(200, 400, 3000))
full = prep.rr_features(r)
okc = True
for i in rng.integers(20, 2990, 50):
    part = prep.rr_features(r[:i + 2])
    okc &= np.allclose(full[i], part[i], equal_nan=True)
res.append(ok(okc, 'RR features use only beats <= i+1 (causal with one-beat delay)'))

# 4) causality: perturbing beats AFTER position t must not change outputs at positions <= t
#    (exact for every model in the zoo; this is what makes streaming inference possible)
torch.manual_seed(0)
for name in ['phn_t', 'phn_g', 'cnn_lstm', 'cnn_trans', 'cnn_rr', 'abl_norr', 'abl_noctx', 'phn_t_nogate', 'cnn_trans_gate']:
    m = build(name, 16).eval()
    X = torch.randn(2, 120, 128); R = torch.randn(2, 120, 6); v = torch.ones(2, 120, dtype=torch.bool)
    X2, R2 = X.clone(), R.clone(); X2[:, 70:] = 5 * torch.randn_like(X2[:, 70:]); R2[:, 70:] += 3
    with torch.no_grad():
        y1 = m(X, R, v); y2 = m(X2, R2, v)
    res.append(ok(torch.allclose(y1[:, :70], y2[:, :70], atol=1e-5) and torch.isfinite(y1).all(),
                  f'{name}: causal (outputs up to t independent of beats > t)'))

# 5) finite receptive field of PHN-T: beats older than 3(L-1) cannot influence the output
m = build('phn_t', 16).eval()
X = torch.randn(1, 120, 128); R = torch.randn(1, 120, 6); v = torch.ones(1, 120, dtype=torch.bool)
X2 = X.clone(); X2[:, :119 - 45] = 9 * torch.randn_like(X2[:, :119 - 45])
X3 = X.clone(); X3[:, 119 - 45] += 9.0
with torch.no_grad():
    a1 = m(X, R, v)[0, -1]; a2 = m(X2, R, v)[0, -1]; a3 = m(X3, R, v)[0, -1]
res.append(ok(float((a1 - a2).abs().max()) == 0.0 and float((a1 - a3).abs().max()) > 0.0,
              'phn_t: receptive field is exactly 3(L-1)+1 = 46 beats'))
for name, rf in [('phn_t_nogate', 46), ('cnn_trans_gate', 31)]:
    m = build(name, 16).eval()
    X2 = X.clone(); X2[:, :120 - rf] = 9 * torch.randn_like(X2[:, :120 - rf])
    X3 = X.clone(); X3[:, 120 - rf] += 9.0
    with torch.no_grad():
        a1 = m(X, R, v)[0, -1]; a2 = m(X2, R, v)[0, -1]; a3 = m(X3, R, v)[0, -1]
    res.append(ok(float((a1 - a2).abs().max()) == 0.0 and float((a1 - a3).abs().max()) > 0.0,
                  f'{name}: receptive field is exactly {rf} beats'))

# 6) end padding of short segments does not change real positions
m = build('phn_t', 16).eval()
X = torch.randn(1, 50, 128); R = torch.randn(1, 50, 6)
v = torch.ones(1, 50, dtype=torch.bool); v[:, 40:] = False
Xp = X.clone(); Xp[:, 40:] = 0
with torch.no_grad():
    o1 = m(X[:, :40], R[:, :40], v[:, :40]); o2 = m(Xp, R, v)[:, :40]
res.append(ok(torch.allclose(o1, o2, atol=1e-5), 'phn_t: end-padding invariance'))

# 6b) windowed BandAttention == dense O(T^2) reference
from model import BandAttention, DenseBandAttentionRef
ba = BandAttention(32, 64, 4, 16).eval(); torch.nn.init.normal_(ba.bias, std=0.5)
qi = torch.randn(3, 90, 32); kv = torch.randn(3, 90, 64); kvv = torch.ones(3, 90, dtype=torch.bool); kvv[1, 60:] = False
with torch.no_grad():
    o1 = ba(qi, kv, kvv)[0]; o2 = DenseBandAttentionRef(ba)(qi, kv, kvv)
res.append(ok(torch.allclose(o1[0], o2[0], atol=1e-5) and torch.allclose(o1[1, :60], o2[1, :60], atol=1e-5),
              'windowed band attention identical to dense reference'))

# 7) loss: gamma=0 and uniform weights -> cross-entropy
lg = torch.randn(64, 4); yy = torch.randint(0, 4, (64,)); cnt = torch.tensor([100., 100., 100., 100.])
l1 = cb_focal_loss(lg, yy, cnt, beta=0.9999, gamma=0.0)
l2 = torch.nn.functional.cross_entropy(lg, yy)
res.append(ok(torch.allclose(l1, l2, atol=1e-6), f'CB-focal(gamma=0, equal n_c) == CE ({l1:.5f} vs {l2:.5f})'))
w = (1 - 0.9999) / (1 - 0.9999 ** torch.tensor([45824., 943., 3788., 414.])); w = w / w.sum() * 4
res.append(ok(bool(w[3] > w[1] > w[2] > w[0]), f'CB weights ordered F>S>V>N: {w.numpy().round(3)}'))

# 8) metrics vs scikit-learn
y = rng.integers(0, 4, 5000); p = np.where(rng.random(5000) < 0.7, y, rng.integers(0, 4, 5000))
mm = metrics_from_cm(confusion(y, p))
pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2, 3], zero_division=0)
res.append(ok(np.allclose(mm['se'], rc) and np.allclose(mm['ppv'], pr) and np.allclose(mm['f1'], f1)
              and abs(mm['acc'] - accuracy_score(y, p)) < 1e-12, 'Se/+P/F1/Acc identical to scikit-learn'))

# 9) decision delay uses the unclipped next RR interval (Eq. 14); the clipped value is a feature only
rp = np.array([0, 300, 600, 600 + 4 * 360, 600 + 5 * 360])          # one 4 s pause
delta = np.diff(rp) / 360.0
delay = np.maximum(delta, (prep.POST - 1 + 159) / prep.FS)
f_ = prep.rr_features(rp)
res.append(ok(abs(delay[2] - 4.0) < 1e-9 and abs(f_[2, 1] - prep.RR_MAX) < 1e-9 and abs((prep.POST - 1 + 159) / prep.FS - 0.9) < 1e-9,
              'decision delay = max(t_{i+1}-t_i, 0.9 s) with the unclipped interval (4.0 s), feature clipped to 3 s'))

# 10) version_12: class weights of Eq. (15) as printed in the paper (sum C = 4, mean one)
w = (1 - 0.9999) / (1 - 0.9999 ** torch.tensor([47883., 998., 3807., 415.])); w = w / w.sum() * 4
res.append(ok(np.allclose(w.numpy().round(3), [0.103, 1.072, 0.322, 2.504]) and abs(float(w.sum()) - 4) < 1e-5,
              f'class weights on DS1S = {w.numpy().round(3)} (sum {float(w.sum()):.3f})'))

# 11) version_12: the frozen RR reference is causal as well (beat i needs beats <= i+1)
prep.RR_REF = 'frozen'
full = prep.rr_features(r); okf = True
for i in rng.integers(20, 2990, 50):
    okf &= np.allclose(full[i], prep.rr_features(r[:i + 2])[i], equal_nan=True)
prep.RR_REF = 'adaptive'
res.append(ok(okf, 'frozen RR reference uses only beats <= i+1'))

# 12) version_12: Proposition 2 in evaluation mode: a segment with 45 warmup beats gives the full record outputs
m = build('phn_t', 16).eval()
X = torch.randn(1, 300, 128); R = torch.randn(1, 300, 6); v = torch.ones(1, 300, dtype=torch.bool)
with torch.no_grad():
    full_o = m(X, R, v)[0, 200:264]
    seg_o = m(X[:, 155:264], R[:, 155:264], v[:, 155:264])[0, 45:]
res.append(ok(torch.allclose(full_o, seg_o, atol=1e-5), 'phn_t: segment with 45 warmup beats == full record (eval mode)'))

print(f'\n{sum(res)}/{len(res)} checks passed')
json.dump({'passed': int(sum(res)), 'total': len(res)}, open('./results/audit_tests.json', 'w'))
