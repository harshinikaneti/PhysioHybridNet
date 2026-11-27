"""
latency.py -- exact streaming (beat-by-beat) inference and latency/complexity measurement.
(version_3: Streamer also supports the fusion variants 'xattn_nogate' and 'last_gate'.)

For every arriving beat the streaming engine performs ONE morphology-CNN pass and an
incremental update of the rhythm-context encoder:
  PHN-T / CNN-Transformer : per-layer key/value caches of the last L beats  -> O(N_l L d) per beat
  PHN-G / CNN-LSTM         : recurrent state + cache of the last L hidden states
The script (i) verifies that streaming outputs equal full-record outputs (audit), and
(ii) measures the per-beat latency (batch 1, single thread) and parameter/FLOP counts.

Usage:  python latency.py --runs ./results/runs --out ./results/latency.json
"""
import argparse, json, os, time, math
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F
from model import build, n_params, PhysioHybridNet, CNNOnly, CNNRR, CNNLSTM
from train import RecordSet


def _proj(ba, x):
    return x.view(ba.h, ba.dh)


class BandCache:
    """Key/value cache of the last L positions for one BandAttention module."""
    def __init__(self, ba):
        self.ba, self.K, self.V = ba, deque(maxlen=ba.L), deque(maxlen=ba.L)

    def step(self, q_in, kv):
        ba = self.ba
        q = ba.Wq(q_in).view(ba.h, ba.dh)
        self.K.append(ba.Wk(kv).view(ba.h, ba.dh)); self.V.append(ba.Wv(kv).view(ba.h, ba.dh))
        K = torch.stack(list(self.K), 1); V = torch.stack(list(self.V), 1)       # (h, n, dh)
        n = K.shape[1]
        s = (q.unsqueeze(1) * K).sum(-1) / math.sqrt(ba.dh)                     # (h, n)
        s = s + ba.bias[:, :n].flip(-1)                                         # deltas n-1..0
        a = s.softmax(-1)
        o = (a.unsqueeze(-1) * V).sum(1).reshape(-1)
        return ba.Wo(o)


class Streamer:
    def __init__(self, model):
        self.m = model.eval()
        m = self.m
        self.kind = ('phn' if isinstance(m, PhysioHybridNet) else
                     'lstm' if isinstance(m, CNNLSTM) else 'rr' if isinstance(m, CNNRR) else 'cnn')
        if self.kind == 'phn':
            if m.rhythm == 'transformer':
                self.caches = [BandCache(l.att) for l in m.rho]
            self.h = None
            if m.fusion in ('xattn', 'xattn_nogate'):
                self.xc = BandCache(m.xatt)
        if self.kind == 'lstm':
            self.state = None

    @torch.no_grad()
    def step(self, x, r):
        """x (W,), r (6,) -> logits (4,)"""
        m = self.m
        if self.kind == 'cnn':
            return m.head(m.phi(x[None]))[0]
        if self.kind == 'rr':
            return m.head(torch.cat([m.phi(x[None])[0], m.psi(r)]))
        if self.kind == 'lstm':
            e = m.phi(x[None])[0]
            z = torch.cat([e, m.psi(r)])[None, None]
            o, self.state = m.lstm(z, self.state)
            return m.head(o[0, 0])
        e = m.phi(x[None])[0]
        u = m.psi(r) if m.use_rr else torch.zeros_like(e)
        z = m.ln(e + u)
        if m.rhythm == 'transformer':
            for lay, c in zip(m.rho, self.caches):
                y = lay.n1(z)
                z = z + c.step(y, y)
                z = z + lay.ff(lay.n2(z))
            H = m.lnH(z)
        elif m.rhythm == 'gru':
            o, self.h = m.rho(z[None, None], self.h)
            H = o[0, 0]
        else:
            H = z
        if m.fusion == 'xattn':
            c = self.xc.step(torch.cat([e, u]), H)
            g = torch.sigmoid(m.gate(torch.cat([e, c])))
            h = g * e + (1 - g) * c
        elif m.fusion == 'xattn_nogate':
            h = self.xc.step(torch.cat([e, u]), H)
        elif m.fusion == 'last_gate':
            g = torch.sigmoid(m.gate(torch.cat([e, H])))
            h = g * e + (1 - g) * H
        else:
            h = H
        return m.head(torch.cat([h, u]) if m.use_rr else h)


def flops_per_beat(model, x, r):
    """FLOPs of one streaming step counted with torch's FlopCounterMode (matmul/conv only)."""
    from torch.utils.flop_counter import FlopCounterMode
    s = Streamer(model)
    for _ in range(model.L if hasattr(model, 'L') else 1):     # fill caches
        s.step(x, r)
    with FlopCounterMode(display=False) as fc:
        s.step(x, r)
    return fc.get_total_flops()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='./results/runs')
    ap.add_argument('--cache', default='./cache')
    ap.add_argument('--out', default='./results/latency.json')
    ap.add_argument('--nbeats', type=int, default=3000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    tr = RecordSet(os.path.join(a.cache, 'DS1.npz'))
    te = RecordSet(os.path.join(a.cache, 'DS2.npz'), tr.rr_mean, tr.rr_std)
    rec = te.recs[0]
    out = {}
    for name in ['phn_t', 'phn_g', 'cnn_trans', 'cnn_lstm', 'cnn_rr', 'cnn']:
        m = build(name, 16)
        f = os.path.join(a.runs, f'{name}_L16_cbfocal_adaptive_s0.pt')
        if os.path.exists(f):
            m.load_state_dict(torch.load(f, map_location='cpu'))
        m.eval()
        # (i) audit: streaming == full-record inference on the first 600 beats of record 100
        n = 600
        with torch.no_grad():
            full = m(rec['X'][None, :n], rec['R'][None, :n], torch.ones(1, n, dtype=torch.bool))[0]
        s = Streamer(m)
        st = torch.stack([s.step(rec['X'][i], rec['R'][i]) for i in range(n)])
        err = float((st - full).abs().max())
        # (ii) latency: per-beat streaming step, batch 1, 1 thread
        s = Streamer(m)
        for i in range(50): s.step(rec['X'][i], rec['R'][i])          # warm-up
        ts = []
        for i in range(50, 50 + a.nbeats):
            j = i % len(rec['y'])
            t0 = time.perf_counter(); s.step(rec['X'][j], rec['R'][j]); ts.append(time.perf_counter() - t0)
        ts = np.array(ts) * 1e3
        fl = flops_per_beat(m, rec['X'][0], rec['R'][0])
        out[name] = dict(params=n_params(m), stream_max_abs_err=err, lat_ms_mean=float(ts.mean()),
                         lat_ms_p50=float(np.percentile(ts, 50)), lat_ms_p95=float(np.percentile(ts, 95)),
                         flops_per_beat=int(fl), size_kb_fp32=n_params(m) * 4 / 1024)
        print(name, json.dumps(out[name]), flush=True)
    import platform
    out['_machine'] = dict(processor=platform.processor() or platform.machine(), torch=torch.__version__,
                           threads=torch.get_num_threads())
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
