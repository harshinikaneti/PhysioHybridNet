"""
latency_v3.py -- complexity, streaming latency and decision delay

Measured on the machine it runs on (batch 1, one thread, PyTorch CPU):
  (i)   streaming equivalence: beat by beat outputs equal full record outputs (first 600 beats)
  (ii)  model step latency per beat (mean, p50, p95 over --nbeats beats), FLOPs, parameters
  (iii) INT8 dynamic quantisation of the linear layers of PHN-T (latency only; accuracy is
        computed on DS2S with --int8_acc)
  (iv)  signal side cost per beat, amortised over a 30 min record: preprocessing (median filters
        and FIR), fiducial refinement, RR descriptor and window extraction (prep.py code)
  (v)   decision delay on DS2S from the annotated R peaks: delay_i = max(Delta_i, 0.9 s) + tau_c
        with Delta_i = t_{i+1} - t_i NOT clipped (the clipped value is used only as a feature)
Usage: python latency_v3.py --runs ./results/runs_v3 --data ./data --out ./results/latency_v3_<host>.json
"""
import argparse, json, os, time, platform, subprocess
import numpy as np
import torch
from model import build, n_params
from train import RecordSet, evaluate
from latency import Streamer, flops_per_beat
import prep

MODELS = ['cnn', 'cnn_rr', 'cnn_lstm', 'cnn_trans', 'phn_g', 'phn_t', 'phn_t_nogate', 'cnn_trans_gate']


def machine():
    info = dict(platform=platform.platform(), machine=platform.machine(), python=platform.python_version(),
                torch=torch.__version__, threads=torch.get_num_threads())
    try:
        txt = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
        for k in ['Model name', 'Vendor ID', 'CPU(s)', 'CPU max MHz', 'BogoMIPS', 'L2 cache', 'L3 cache']:
            for line in txt.splitlines():
                if line.strip().startswith(k + ':'): info[k] = line.split(':', 1)[1].strip()
    except Exception as e:
        info['lscpu_error'] = str(e)
    return info


def step_latency(m, rec, nbeats):
    s = Streamer(m)
    for i in range(50): s.step(rec['X'][i], rec['R'][i])
    ts = []
    for i in range(50, 50 + nbeats):
        j = i % len(rec['y'])
        t0 = time.perf_counter(); s.step(rec['X'][j], rec['R'][j]); ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return dict(lat_ms_mean=float(ts.mean()), lat_ms_p50=float(np.percentile(ts, 50)), lat_ms_p95=float(np.percentile(ts, 95)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='./results/runs_v3')
    ap.add_argument('--cache', default='./cache')
    ap.add_argument('--data', default='./data')
    ap.add_argument('--out', default='./results/latency_v3.json')
    ap.add_argument('--nbeats', type=int, default=3000)
    ap.add_argument('--int8_acc', action='store_true')
    ap.add_argument('--models', default=','.join(MODELS))
    a = ap.parse_args()
    torch.set_num_threads(1)
    tr = RecordSet(os.path.join(a.cache, 'DS1S.npz'))
    te = RecordSet(os.path.join(a.cache, 'DS2S.npz'), tr.rr_mean, tr.rr_std)
    rec = te.recs[0]
    out = {'_machine': machine()}
    for name in a.models.split(','):
        m = build(name, 16)
        f = os.path.join(a.runs, f'S_{name}_L16_s0.pt')
        if os.path.exists(f): m.load_state_dict(torch.load(f, map_location='cpu'))
        m.eval()
        n = 600
        with torch.no_grad():
            full = m(rec['X'][None, :n], rec['R'][None, :n], torch.ones(1, n, dtype=torch.bool))[0]
        s = Streamer(m)
        st = torch.stack([s.step(rec['X'][i], rec['R'][i]) for i in range(n)])
        o = dict(params=n_params(m), stream_max_abs_err=float((st - full).abs().max()),
                 flops_per_beat=int(flops_per_beat(m, rec['X'][0], rec['R'][0])), size_kb_fp32=n_params(m) * 4 / 1024)
        o.update(step_latency(m, rec, a.nbeats))
        if name == 'phn_t':                          # INT8 dynamic quantisation of nn.Linear layers
            q = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
            for mod in q.modules():                  # the quantised kernel needs a batch axis; the step passes 1-D vectors
                if isinstance(mod, torch.ao.nn.quantized.dynamic.Linear):
                    f0 = mod.forward
                    mod.forward = (lambda f: (lambda x: f(x[None])[0] if x.dim() == 1 else f(x)))(f0)
            try:
                o['int8'] = step_latency(q, rec, a.nbeats)
            except RuntimeError as e:                # kept as a guard; reported instead of a latency
                o['int8'] = dict(error=str(e).splitlines()[0])
                out[name] = o; print(name, json.dumps(o), flush=True); continue
            with torch.no_grad():
                fq = q(rec['X'][None, :n], rec['R'][None, :n], torch.ones(1, n, dtype=torch.bool))[0]
            o['int8']['agree_first600'] = float((fq.argmax(-1) == full.argmax(-1)).float().mean())
            if a.int8_acc:
                o['int8']['DS2S_cm'] = evaluate(q, te, 'cpu')[0]['cm']
                o['fp32_DS2S_cm'] = evaluate(m, te, 'cpu')[0]['cm']
        out[name] = o
        print(name, json.dumps({k: v for k, v in o.items() if not k.endswith('_cm')}), flush=True)
    # ---------------------------------------------------------------- signal side cost per beat (record 100)
    import wfdb
    path = os.path.join(a.data, 'mitdb', '100')
    if os.path.exists(path + '.dat'):
        h = wfdb.rdheader(path); ch = h.sig_name.index('MLII')
        x = wfdb.rdrecord(path, channels=[ch]).p_signal[:, 0]; ann = wfdb.rdann(path, 'atr')
        T = {}
        for rep in range(3):
            t0 = time.perf_counter(); y = prep.preprocess(x.astype(np.float64)); t1 = time.perf_counter()
            keep = np.array([s_ in prep.AAMI for s_ in ann.symbol]); r = ann.sample[keep]
            r = prep.refine_fiducials(y, r); t2 = time.perf_counter()
            rr = prep.rr_features(r); t3 = time.perf_counter()
            d = prep.beats_from_signal(x, ann.sample, ann.symbol); t4 = time.perf_counter()
            for k, v in [('preprocess', t1 - t0), ('refine', t2 - t1), ('rr', t3 - t2), ('full_beat_pipeline', t4 - t3)]:
                T.setdefault(k, []).append(v)
        nb = int(keep.sum())
        out['_signal_side'] = dict(record='100', beats=nb, seconds_of_signal=len(x) / prep.FS,
                                   **{k + '_ms_per_beat': float(np.min(v) / nb * 1e3) for k, v in T.items()})
        print('signal side', out['_signal_side'], flush=True)
    # ---------------------------------------------------------------- decision delay on DS2S
    d = np.load(os.path.join(a.cache, 'DS2S.npz'))
    dl = []; n_long = 0; n_next = 0; n_tot = 0
    for k in range(len(d['record_names'])):
        ii = np.where(d['record'] == k)[0]
        rp = d['rpos'][ii].astype(float) / prep.FS; tgt = d['valid'][ii] & (d['label'][ii] < 4)
        delta = np.r_[np.diff(rp), np.nan]
        dd = np.maximum(delta, (prep.POST - 1 + 159) / prep.FS)[tgt]
        dl.append(dd); n_long += int((delta[tgt] > prep.RR_MAX).sum()); n_next += int((delta[tgt] > 0.9).sum()); n_tot += int(tgt.sum())
    dl = np.concatenate(dl)
    out['_decision_delay_DS2S'] = dict(targets=n_tot, median_s=float(np.median(dl)), mean_s=float(dl.mean()),
                                       p95_s=float(np.percentile(dl, 95)), p99_s=float(np.percentile(dl, 99)), max_s=float(dl.max()),
                                       frac_next_R_dominates=n_next / n_tot, n_delta_above_3s=n_long)
    print('delay', out['_decision_delay_DS2S'], flush=True)
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
