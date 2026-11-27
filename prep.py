"""
prep.py -- PhysioHybridNet data pipeline

version_3 additions
  * SUBJECT map: MIT-BIH records 201 and 202 come from the same subject (PhysioNet MITDB
    description).  The conventional de Chazal split puts 201 in DS1 and 202 in DS2, so it is
    record disjoint but not subject disjoint.  --subject builds DS1S = DS1 + 202 and
    DS2S = DS2 - 202 (also for every noisy DS2 file), which is subject disjoint.
  * cv_folds(): fixed patient wise folds inside a training split, balanced on S/V/F counts.
  * --local_k: length K of the local RR reference (default 10), for the CV study of K.

Builds beat-level arrays from PhysioNet records:
  * MIT-BIH Arrhythmia Database (mitdb, 360 Hz, lead MLII)  -> DS1 / DS2 (de Chazal split)
  * MIT-BIH Supraventricular Arrhythmia Database (svdb, 128 Hz, ECG1) -> external test
  * optional NSTDB noise ('bw','em','ma') added to DS2 at a given SNR -> robustness test

Every step is causal or has a bounded look-ahead: the two centred median filters need
36 + 108 samples and the FIR low-pass 15 samples, i.e. 159 samples = 0.442 s at 360 Hz.
Together with the 0.458 s post-R part of the beat window, a beat can be classified
0.90 s after its R peak or at the next R peak, whichever is later.

Usage:  python prep.py --data ./data --out ./cache
        python prep.py --data ./data --out ./cache --noise em --snr 6
"""
import argparse, os, json
import numpy as np
import wfdb
from scipy.ndimage import median_filter
from scipy.signal import firwin, resample_poly

FS = 360                     # working sampling rate (Hz)
PRE, POST = 90, 166          # window around R: samples k-90 ... k+165 (256 samples @360 Hz)
DEC = 2                      # decimate to 180 Hz  -> 128 samples per beat
LOCAL_K = 10                 # beats in the local RR average
GLOBAL_SEC = 300.0           # seconds in the patient-level RR baseline
AMP_K = 32                   # beats in the running amplitude reference
RR_MIN, RR_MAX = 0.15, 3.0   # s, physiological range for RR descriptors
RR_REF = 'adaptive'          # 'adaptive' (paper) | 'frozen' (version_12: reference frozen on premature intervals)
THETA = 0.85                 # frozen reference: an interval < THETA * reference counts as premature

# ANSI/AAMI EC57 mapping of MIT-BIH beat symbols (0=N,1=S,2=V,3=F,4=Q)
AAMI = {**{s: 0 for s in 'NLReBj'}, 'n': 1,
        **{s: 1 for s in 'AaJS'}, **{s: 2 for s in 'VEr'}, 'F': 3,
        **{s: 4 for s in '/fQ?'}}
# 'n' (supraventricular escape) does not occur in MITDB; it is mapped to S.
# 'B' (unspecified bundle branch block) and 'r' (R-on-T PVC) do not occur in MITDB either.

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205,
       207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219,
       221, 222, 228, 231, 232, 233, 234]
PACED = [102, 104, 107, 217]        # excluded per AAMI recommendation
# subject of every MITDB record: all records are different subjects except 201 and 202
SUBJECT = {r: (201 if r == 202 else r) for r in DS1 + DS2 + PACED}
DS1S = sorted(DS1 + [202])          # subject disjoint training split (23 records, 22 subjects)
DS2S = [r for r in DS2 if r != 202] # subject disjoint test split (21 records, 21 subjects)


def cv_folds(names, d, k=3):
    """Deterministic patient wise folds of the records in `names` (one subject per record in
    DS1S except 201/202, which are kept together).  Greedy balancing: subjects sorted by
    their S, V and F counts are assigned to the fold with the smallest running total of the
    class that subject contributes most to (relative to the class total)."""
    lab = d['label']; rec = d['record']; ok = d['valid'] & (lab < 4)
    cnt = {n: np.bincount(lab[ok & (rec == i)], minlength=4) for i, n in enumerate(names)}
    subj = {}
    for n in names:
        subj.setdefault(SUBJECT.get(int(n), int(n)), []).append(n)
    tot = np.sum([cnt[n] for n in names], 0).astype(float) + 1
    groups = sorted(subj.values(), key=lambda g: (-max(sum(cnt[n] for n in g)[1:] / tot[1:]), g[0]))
    folds = [[] for _ in range(k)]; acc = np.zeros((k, 4))
    for g in groups:
        c = sum(cnt[n] for n in g) / tot
        cls = 1 + int(np.argmax(c[1:]))
        f = int(np.lexsort((acc.sum(1), acc[:, cls]))[0])
        folds[f] += g; acc[f] += c
    return [sorted(f) for f in folds]


def subset(src, dst, drop=(), add_from=None, add=()):
    """Write split `dst` = records of `src` minus `drop`, plus records `add` taken from
    `add_from`.  Records are copied unchanged (every feature is computed per record)."""
    parts = []
    for path, keep in [(src, lambda n: n not in drop), (add_from, lambda n: n in add)]:
        if path is None: continue
        d = np.load(path)
        names = [str(x) for x in d['record_names']]
        for i, n in enumerate(names):
            if keep(n):
                m = d['record'] == i
                parts.append((n, {k: d[k][m] for k in ['beats', 'rr', 'label', 'valid', 'rpos']}))
    parts.sort(key=lambda x: int(x[0]))
    out = {k: np.concatenate([p[1][k] for p in parts]) for k in ['beats', 'rr', 'label', 'valid', 'rpos']}
    out['record'] = np.concatenate([np.full(len(p[1]['label']), i) for i, p in enumerate(parts)])
    out['record_names'] = np.array([p[0] for p in parts])
    np.savez_compressed(dst, **out)
    m = out['valid'] & (out['label'] < 4)
    print(os.path.basename(dst), 'records', len(parts), 'targets', int(m.sum()),
          'N/S/V/F', np.bincount(out['label'][m], minlength=4).tolist())

_LP = firwin(31, 35.0, fs=FS)       # 35 Hz linear-phase Hamming FIR (look-ahead 15 samples)


def preprocess(x):
    """Baseline removal with 200/600 ms median filters (de Chazal et al.) + 35 Hz low-pass.
    Centred filters -> look-ahead of 36 + 108 + 15 = 159 samples (0.442 s)."""
    b = median_filter(x, size=int(0.2 * FS) | 1, mode='nearest')
    b = median_filter(b, size=int(0.6 * FS) | 1, mode='nearest')
    y = x - b
    return np.convolve(y, _LP, mode='same')


REFINE = 18                  # +-50 ms search for the R maximum


def refine_fiducials(y, r, half=REFINE):
    """Move each annotated fiducial to the maximum of |y| within +-50 ms.
    MIT-BIH annotations already sit on the R maximum (median offset 0 samples), but other
    databases (e.g. SVDB) and real-time QRS detectors place the fiducial up to ~30 ms away,
    which would corrupt the beat alignment and the amplitude reference.  Label-free; needs
    a look-ahead of 18 samples, which is already covered by the window look-ahead."""
    out = r.copy()
    for i, k in enumerate(r):
        a, b = max(0, k - half), min(len(y), k + half + 1)
        if b > a:
            out[i] = a + int(np.argmax(np.abs(y[a:b])))
    return out


def rr_features(r_samples, fs=FS):
    """Causal patient-adaptive RR features for beat i (needs R_{i-1}, R_i, R_{i+1}).
    Returns (n, 6): [pre, post, local, log(pre/local), log(post/local), log(local/global)]"""
    t = r_samples / fs
    n = len(t)
    pre = np.full(n, np.nan); post = np.full(n, np.nan)
    pre[1:] = np.diff(t); post[:-1] = np.diff(t)
    # physiological clipping: gaps without beat annotations (e.g. ventricular flutter
    # episodes in record 207) would otherwise create RR values of up to 100 s
    pre = np.clip(pre, RR_MIN, RR_MAX); post = np.clip(post, RR_MIN, RR_MAX)
    local = np.full(n, np.nan); glob = np.full(n, np.nan)
    csum = np.nancumsum(np.nan_to_num(pre))
    acc = []; nrej = 0                                       # frozen reference (version_12)
    for i in range(1, n):
        if RR_REF == 'frozen':
            # causal: the reference ignores intervals shorter than THETA times the current
            # reference, so it does not adapt inside a run of premature beats; after LOCAL_K
            # consecutive rejections it accepts again (sustained change of rate)
            ref = np.mean(acc[-LOCAL_K:]) if acc else pre[i]
            if pre[i] >= THETA * ref or nrej >= LOCAL_K:
                acc.append(pre[i]); nrej = 0
            else:
                nrej += 1
            local[i] = np.mean(acc[-LOCAL_K:])
        else:
            lo = max(1, i - LOCAL_K + 1)
            local[i] = pre[lo:i + 1].mean()                  # past (and current) only
        j = np.searchsorted(t, t[i] - GLOBAL_SEC)             # beats within last 300 s
        j = max(j, 1)
        glob[i] = (csum[i] - csum[j - 1]) / (i - j + 1)
    f = np.stack([pre, post, local,
                  np.log(pre / local), np.log(post / local), np.log(local / glob)], 1)
    return f


def beats_from_signal(x, r, sym):
    """x: raw ECG at 360 Hz, r: R sample indices, sym: annotation symbols."""
    y = preprocess(x.astype(np.float64))
    keep = np.array([s in AAMI for s in sym])
    r, sym = r[keep], np.array(sym)[keep]
    r = refine_fiducials(y, r)
    lab = np.array([AAMI[s] for s in sym], dtype=np.int64)
    rr = rr_features(r)
    # running amplitude reference: median |y(R)| of the last AMP_K beats (causal)
    ra = np.abs(y[np.clip(r, 0, len(y) - 1)])
    amp = np.array([np.median(ra[max(0, i - AMP_K + 1):i + 1]) for i in range(len(r))])
    amp = np.maximum(amp, 1e-3)
    W = np.zeros((len(r), (PRE + POST) // DEC), np.float32)
    valid = np.zeros(len(r), bool)
    for i, ri in enumerate(r):
        a, b = ri - PRE, ri + POST
        if a < 0 or b > len(y):
            continue
        seg = y[a:b] / amp[i]
        W[i] = seg.reshape(-1, DEC).mean(1)                  # 2x decimation (after 35 Hz LP)
        valid[i] = True
    valid &= np.isfinite(rr).all(1)                          # needs pre, post, local, global
    return dict(beats=W, rr=rr.astype(np.float32), label=lab, valid=valid,
                rpos=r.astype(np.int64))


def load_mitdb(path, rec, noise=None, snr=None):
    h = wfdb.rdheader(os.path.join(path, str(rec)))
    ch = h.sig_name.index('MLII')
    s = wfdb.rdrecord(os.path.join(path, str(rec)), channels=[ch]).p_signal[:, 0]
    if noise is not None:
        s = add_noise(s, noise, snr)
    a = wfdb.rdann(os.path.join(path, str(rec)), 'atr')
    return beats_from_signal(s, a.sample, a.symbol)


_NOISE = {}
def add_noise(s, kind, snr_db, seed=0):
    """Add NSTDB noise (first channel) to signal s at the requested SNR (power ratio).
    The noise segment start is drawn with a fixed seed so all models see identical noise."""
    if kind not in _NOISE:
        nr = wfdb.rdrecord(os.path.join(NOISE_PATH, kind)).p_signal[:, 0]
        _NOISE[kind] = nr - nr.mean()
    n = _NOISE[kind]
    rng = np.random.default_rng(seed + len(s))
    reps = int(np.ceil(len(s) / len(n))) + 1
    nn = np.tile(n, reps)
    st = rng.integers(0, len(n))
    nn = nn[st:st + len(s)]
    ps = np.var(s - median_filter(s, size=int(0.6 * FS) | 1, mode='nearest'))
    pn = np.var(nn)
    return s + nn * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))


def load_svdb(path, rec):
    h = wfdb.rdheader(os.path.join(path, rec))
    s = wfdb.rdrecord(os.path.join(path, rec), channels=[0]).p_signal[:, 0]
    fs = h.fs                                                # 128 Hz
    s = resample_poly(s, 45, 16)                             # 128 -> 360 Hz
    a = wfdb.rdann(os.path.join(path, rec), 'atr')
    r = np.round(a.sample * FS / fs).astype(np.int64)
    return beats_from_signal(s, r, a.symbol)


def save(out, name, recs):
    keys = ['beats', 'rr', 'label', 'valid', 'rpos']
    d = {k: np.concatenate([r[k] for r in recs.values()]) for k in keys}
    d['record'] = np.concatenate([np.full(len(r['label']), i) for i, r in enumerate(recs.values())])
    d['record_names'] = np.array([str(k) for k in recs.keys()])
    np.savez_compressed(os.path.join(out, name + '.npz'), **d)
    m = d['valid'] & (d['label'] < 4)
    cnt = np.bincount(d['label'][m], minlength=4)
    print(f'{name}: records={len(recs)} beats={len(d["label"])} targets={m.sum()} '
          f'N/S/V/F={cnt.tolist()}')
    return cnt.tolist()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='./data')
    ap.add_argument('--out', default='./cache')
    ap.add_argument('--noise', default=None)
    ap.add_argument('--snr', type=float, default=None)
    ap.add_argument('--subject', action='store_true', help='build the subject disjoint splits from existing files')
    ap.add_argument('--local_k', type=int, default=10)
    ap.add_argument('--rr_ref', default='adaptive', choices=['adaptive', 'frozen'])
    ap.add_argument('--only_train', action='store_true', help='write DS1/DS1S only (CV studies)')
    a = ap.parse_args()
    LOCAL_K = a.local_k
    RR_REF = a.rr_ref
    os.makedirs(a.out, exist_ok=True)
    mit = os.path.join(a.data, 'mitdb')
    NOISE_PATH = os.path.join(a.data, 'nstdb')
    if a.subject:
        C = lambda n: os.path.join(a.out, n + '.npz')
        subset(C('DS1'), C('DS1S'), add_from=C('DS2'), add=('202',))
        if os.path.exists(C('DS2')): subset(C('DS2'), C('DS2S'), drop=('202',))
        for f in sorted(os.listdir(a.out)):
            if f.startswith('DS2_') and f.endswith('dB.npz'):
                subset(C(f[:-4]), C('DS2S' + f[3:-4]), drop=('202',))
    elif a.only_train:
        recs = {r: load_mitdb(mit, r) for r in DS1S}
        save(a.out, 'DS1S', recs)
    elif a.noise:
        recs = {r: load_mitdb(mit, r, a.noise, a.snr) for r in DS2}
        save(a.out, f'DS2_{a.noise}_{int(a.snr)}dB', recs)
    else:
        stats = {}
        stats['DS1'] = save(a.out, 'DS1', {r: load_mitdb(mit, r) for r in DS1})
        stats['DS2'] = save(a.out, 'DS2', {r: load_mitdb(mit, r) for r in DS2})
        sv = os.path.join(a.data, 'svdb')
        svrecs = sorted(f[:-4] for f in os.listdir(sv) if f.endswith('.hea'))
        stats['SVDB'] = save(a.out, 'SVDB', {r: load_svdb(sv, r) for r in svrecs})
        json.dump(stats, open(os.path.join(a.out, 'class_counts.json'), 'w'), indent=1)
