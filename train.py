"""
train.py -- training / evaluation of PhysioHybridNet and baselines

version_3: --train/--test/--ext choose the split files (subject disjoint protocol: DS1S -> DS2S);
--fold/--nfolds run patient wise cross validation inside the training split (validation
records replace the test set; nothing outside the training split is read); --monitor sets how
often DS2 is logged (0 = never, it is never used for selection).

Protocol (inter-patient, ANSI/AAMI EC57): train on DS1, test on DS2.  No DS2 (or SVDB) beat
is used for training, tuning or model selection; the model after the LAST epoch is reported.
DS2 metrics are logged every epoch for the learning-curve figure only.

Training uses contiguous beat segments: each segment holds up to T target beats preceded by a
warm-up of n_layers*(L-1) context beats (no loss on warm-up beats), so every target sees the
same causal context as in streaming inference.  Evaluation runs on full records.

Example:  python train.py --model phn_t --epochs 80 --seed 0
Runs on Apple-silicon GPUs (MPS), CUDA or CPU automatically.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from model import build, n_params

CLASSES = ['N', 'S', 'V', 'F']


def get_device(force=None):
    if force: return torch.device(force)
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ----------------------------------------------------------------------------- data
class RecordSet:
    """One split, kept as a list of per-record tensors."""
    def __init__(self, path, rr_mean=None, rr_std=None, rr_mode='adaptive', records=None):
        d = dict(np.load(path))
        if records is not None:                   # keep only the listed records (cross validation)
            names = [str(x) for x in d['record_names']]
            keep_k = [names.index(str(r)) for r in records]
            m = np.isin(d['record'], keep_k)
            remap = {k: i for i, k in enumerate(keep_k)}
            d = {k: (v[m] if k not in ('record_names',) and len(v) == len(m) else v) for k, v in d.items()}
            d['record'] = np.array([remap[k] for k in d['record']])
            d['record_names'] = np.array([names[k] for k in keep_k])
        rr = np.nan_to_num(d['rr'].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if rr_mean is None:                       # statistics from the training records only
            m = d['valid']
            rr_mean, rr_std = rr[m].mean(0), rr[m].std(0) + 1e-6
        self.rr_mean, self.rr_std = rr_mean, rr_std
        rr = (rr - rr_mean) / rr_std
        rr[~d['valid']] = 0.0                     # beats without a complete RR descriptor
        if rr_mode == 'raw':                      # ablation: drop the patient-adaptive ratios
            rr[:, 3:] = 0.0
        tgt = d['valid'] & (d['label'] < 4)
        self.recs = []
        for k in range(len(d['record_names'])):
            ii = np.where(d['record'] == k)[0]
            self.recs.append(dict(X=torch.from_numpy(d['beats'][ii].astype(np.float32)),
                                  R=torch.from_numpy(rr[ii]),
                                  y=torch.from_numpy(np.where(tgt[ii], d['label'][ii], -1)),
                                  name=str(d['record_names'][k])))
        self.n_targets = int(tgt.sum())
        self.counts = torch.bincount(torch.from_numpy(d['label'][tgt]), minlength=4).float()

    def segments(self, T, warm, gen):
        """Random-offset tiling of every record into target blocks of <= T beats.
        Returns (record, input_start, target_start, end)."""
        segs = []
        for r, rec in enumerate(self.recs):
            n = len(rec['y'])
            off = int(torch.randint(0, T, (1,), generator=gen))
            b = sorted(set([0] + list(range(off, n, T)) + [n]))
            for s, e in zip(b[:-1], b[1:]):
                segs.append((r, max(0, s - warm), s, e))
        return segs

    def collate(self, segs, aug=False, gen=None):
        Lmax = max(e - a for _, a, _, e in segs)
        B = len(segs); W = self.recs[0]['X'].shape[1]
        X = torch.zeros(B, Lmax, W); R = torch.zeros(B, Lmax, 6)
        y = torch.full((B, Lmax), -1, dtype=torch.long); valid = torch.zeros(B, Lmax, dtype=torch.bool)
        for b, (r, a, s, e) in enumerate(segs):
            rec = self.recs[r]; n = e - a
            X[b, :n] = rec['X'][a:e]; R[b, :n] = rec['R'][a:e]; valid[b, :n] = True
            y[b, s - a:n] = rec['y'][s:e]                     # loss only on target positions
        if aug:                                               # physiology-plausible perturbations
            sc = 1 + 0.15 * (2 * torch.rand(B, Lmax, 1, generator=gen) - 1)
            nz = 0.05 * torch.rand(B, Lmax, 1, generator=gen) * torch.randn(B, Lmax, W, generator=gen)
            t = torch.linspace(0, 1, W)
            ph = 2 * np.pi * torch.rand(B, Lmax, 1, generator=gen)
            bw = 0.1 * torch.rand(B, Lmax, 1, generator=gen) * torch.sin(2 * np.pi * 0.7 * t + ph)
            X = (X * sc + nz + bw) * valid.unsqueeze(-1)
        return X, R, valid, y


# ----------------------------------------------------------------------------- loss
def cb_focal_loss(logits, y, counts, beta=0.9999, gamma=2.0):
    """Class-balanced focal loss.
    alpha_c = (1-beta)/(1-beta^{n_c}), normalised to sum_c alpha_c = C   (Cui et al., CVPR 2019)
    l = -alpha_y (1-p_y)^gamma log p_y                                    (Lin et al., ICCV 2017)"""
    eff = 1.0 - torch.pow(beta, counts)
    a = (1.0 - beta) / eff
    a = a / a.sum() * len(counts)
    lp = F.log_softmax(logits, -1).gather(1, y[:, None]).squeeze(1)
    return (-a[y] * (1 - lp.exp()) ** gamma * lp).mean()


# ----------------------------------------------------------------------------- metrics
def confusion(y, p, k=4):
    cm = np.zeros((k, k), np.int64)
    np.add.at(cm, (y, p), 1)
    return cm


def metrics_from_cm(cm):
    tp = np.diag(cm).astype(float)
    fn = cm.sum(1) - tp; fp = cm.sum(0) - tp; tn = cm.sum() - tp - fn - fp
    with np.errstate(divide='ignore', invalid='ignore'):
        se = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        ppv = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        sp = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
        f1 = np.where((tp + fn > 0) & (np.nan_to_num(se) + ppv > 0),
                      2 * np.nan_to_num(se) * ppv / (np.nan_to_num(se) + ppv), 0.0)
    present = cm.sum(1) > 0
    return dict(acc=float(tp.sum() / cm.sum()), se=se.tolist(), ppv=ppv.tolist(), sp=sp.tolist(),
                f1=f1.tolist(), macro_f1=float(np.mean(f1[present])), cm=cm.tolist())


@torch.no_grad()
def evaluate(model, ds, dev, chunk=512, warm=None):
    """Streaming-equivalent inference.  Records are processed in chunks of `chunk` target beats,
    each preceded by `warm` context beats; with warm >= receptive field - 1 the outputs are
    identical to full-record inference (verified in test_audit.py).  warm=None -> full record."""
    model.eval()
    P, Y, RN = [], [], []
    for k, rec in enumerate(ds.recs):
        n = len(rec['y'])
        out = []
        starts = [0] if warm is None else list(range(0, n, chunk))
        for s in starts:
            a = 0 if warm is None else max(0, s - warm)
            e = n if warm is None else min(n, s + chunk)
            X, R = rec['X'][None, a:e].to(dev), rec['R'][None, a:e].to(dev)
            valid = torch.ones(1, e - a, dtype=torch.bool, device=dev)
            out.append(model(X, R, valid)[0, s - a:].float().softmax(-1).cpu())
        p = torch.cat(out)
        m = rec['y'] >= 0
        P.append(p[m]); Y.append(rec['y'][m]); RN.append(np.full(int(m.sum()), k))
    P = torch.cat(P).numpy(); Y = torch.cat(Y).numpy()
    return metrics_from_cm(confusion(Y, P.argmax(1))), P, Y, np.concatenate(RN)


def warmup_beats(model, name, L):
    """Number of context beats a target depends on (receptive field - 1)."""
    if name in ('cnn', 'cnn_rr', 'abl_noctx'):
        return 0
    if getattr(model, 'rhythm', '') == 'transformer':
        return (len(model.rho) + (1 if model.fusion in ('xattn', 'xattn_nogate') else 0)) * (L - 1)
    return 3 * (L - 1)                      # recurrent models: warm-up of the hidden state


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='phn_t')
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--T', type=int, default=64, help='target beats per training segment')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--bs', type=int, default=32, help='segments per batch')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--loss', default='cbfocal', choices=['cbfocal', 'ce'])
    ap.add_argument('--rr', default='adaptive', choices=['adaptive', 'raw'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cache', default='./cache')
    ap.add_argument('--out', default='./results/runs')
    ap.add_argument('--tag', default='')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--device', default=None)
    ap.add_argument('--train', default='DS1', help='training split file in --cache (DS1 or DS1S)')
    ap.add_argument('--test', default='DS2', help='test split file (DS2 or DS2S)')
    ap.add_argument('--ext', default='SVDB', help='external test split file')
    ap.add_argument('--fold', type=int, default=-1, help='>=0: patient wise CV fold inside --train')
    ap.add_argument('--nfolds', type=int, default=3)
    ap.add_argument('--monitor', type=int, default=1, help='log test metrics every n epochs (0 = never)')
    ap.add_argument('--budget', type=float, default=0, help='>0: stop after this many seconds, save a checkpoint '
                    'and exit with code 3; rerunning the same command resumes exactly (all RNG states saved)')
    a = ap.parse_args()
    T_START = time.time()
    if a.threads: torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = get_device(a.device)
    trf = os.path.join(a.cache, a.train + '.npz')
    if a.fold >= 0:                               # patient wise CV: validation records come from the training split
        from prep import cv_folds
        names = [str(x) for x in np.load(trf)['record_names']]
        folds = cv_folds(names, np.load(trf), a.nfolds)
        val = folds[a.fold]; fit = [r for r in names if r not in val]
        tr = RecordSet(trf, rr_mode=a.rr, records=fit)
        te = RecordSet(trf, tr.rr_mean, tr.rr_std, a.rr, records=val)
        ex = None
    else:
        tr = RecordSet(trf, rr_mode=a.rr)
        te = RecordSet(os.path.join(a.cache, a.test + '.npz'), tr.rr_mean, tr.rr_std, a.rr)
        exf = os.path.join(a.cache, a.ext + '.npz')
        ex = RecordSet(exf, tr.rr_mean, tr.rr_std, a.rr) if os.path.exists(exf) else None
    model = build(a.model, a.L).to(dev)
    warm = warmup_beats(model, a.model, a.L)
    # exact chunking for finite-receptive-field models; recurrent models are evaluated on full records
    ev_warm = None                     # exact full-record (streaming-equivalent) evaluation
    counts = tr.counts.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    gen = torch.Generator().manual_seed(a.seed)
    nseg = len(tr.segments(a.T, warm, torch.Generator().manual_seed(0)))
    steps = a.epochs * (int(np.ceil(nseg / a.bs)) + 2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    name = a.tag or f'{a.model}_L{a.L}_{a.loss}_{a.rr}_s{a.seed}'
    os.makedirs(a.out, exist_ok=True)
    print(f'{name}: params={n_params(model)} targets train={tr.n_targets} DS2={te.n_targets} '
          f'SVDB={ex.n_targets if ex else 0} warm={warm} dev={dev}', flush=True)
    hist = []; ep0 = 1
    ckpt = os.path.join(a.out, name + '.ckpt')
    if os.path.exists(ckpt):                      # resume: identical to an uninterrupted run
        C = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(C['model']); opt.load_state_dict(C['opt']); sched.load_state_dict(C['sched'])
        gen.set_state(C['gen']); torch.set_rng_state(C['rng']); hist = C['hist']; ep0 = C['ep'] + 1
        print(f'resumed {name} at epoch {ep0}', flush=True)
    def pause(done_ep):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        gen=gen.get_state(), rng=torch.get_rng_state(), hist=hist, ep=done_ep), ckpt + '.tmp')
        os.replace(ckpt + '.tmp', ckpt)
        print(f'PAUSED {name} after epoch {done_ep}', flush=True)
        raise SystemExit(3)
    last_ep_time = 0.0
    for ep in range(ep0, a.epochs + 1):
        if (a.budget and time.time() - T_START + 1.3 * last_ep_time > a.budget) or os.path.exists(os.path.join(a.out, 'STOP')):
            pause(ep - 1)                         # time budget reached, or STOP file: checkpoint and exit(3)
        model.train(); t0 = time.time(); tot = 0.0; nb = 0
        segs = tr.segments(a.T, warm, gen)
        order = torch.randperm(len(segs), generator=gen).tolist()
        for s in range(0, len(order), a.bs):
            X, R, valid, y = tr.collate([segs[i] for i in order[s:s + a.bs]], aug=True, gen=gen)
            X, R, valid, y = X.to(dev), R.to(dev), valid.to(dev), y.to(dev)
            logits = model(X, R, valid)
            m = y >= 0
            if m.sum() == 0: continue
            lg, yy = logits[m], y[m]
            loss = cb_focal_loss(lg, yy, counts) if a.loss == 'cbfocal' else F.cross_entropy(lg, yy)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item(); nb += 1
        rec = dict(epoch=ep, loss=tot / nb, time=time.time() - t0); last_ep_time = rec['time']
        if a.monitor and (ep % a.monitor == 0 or ep == a.epochs):
            mt = evaluate(model, te, dev, warm=ev_warm)[0]               # monitoring only (no model selection)
            rec.update(ds2_acc=mt['acc'], ds2_macro_f1=mt['macro_f1'], ds2_f1=mt['f1'],
                       ds2_se=mt['se'], ds2_ppv=mt['ppv'])
        hist.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else
                              ([round(x, 3) for x in v] if isinstance(v, list) else v))
                          for k, v in rec.items() if k not in ('ds2_se', 'ds2_ppv')}), flush=True)
    if a.budget and ep0 <= a.epochs and time.time() - T_START > a.budget - 75:
        pause(a.epochs)                           # leave the final evaluation for the next call
    m2, P2, Y2, R2 = evaluate(model, te, dev, warm=ev_warm)
    if ex is not None:
        m3, P3, Y3, R3 = evaluate(model, ex, dev, warm=ev_warm)
    else:
        m3, P3, Y3, R3 = {'macro_f1': float('nan')}, np.zeros((0, 4)), np.zeros(0), np.zeros(0)
    res = dict(name=name, args=vars(a), params=n_params(model), warm=warm, history=hist, DS2=m2, SVDB=m3)
    json.dump(res, open(os.path.join(a.out, name + '.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(a.out, name + '_pred.npz'), P2=P2.astype(np.float16), Y2=Y2.astype(np.int8),
                        R2=R2.astype(np.int16), P3=P3.astype(np.float16), Y3=Y3.astype(np.int8), R3=R3.astype(np.int16))
    torch.save(model.state_dict(), os.path.join(a.out, name + '.pt'))
    if os.path.exists(ckpt): os.remove(ckpt)
    print('FINAL', name, json.dumps({'DS2_macroF1': round(m2['macro_f1'], 4),
                                     'DS2_se': np.round(m2['se'], 4).tolist(),
                                     'DS2_ppv': np.round(m2['ppv'], 4).tolist(),
                                     'SVDB_macroF1': round(float(m3['macro_f1']), 4)}), flush=True)


if __name__ == '__main__':
    main()
