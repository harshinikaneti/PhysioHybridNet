"""
model.py -- PhysioHybridNet and baselines

version_3: two fusion variants added for the 2x2 ablation of cross attention and gate
  fusion='xattn_nogate' : h_i = c_i                                   (cross attention, no gate)
  fusion='last_gate'    : g_i = sigmoid(W_g[e_i ; H_i]), h_i = g_i*e_i + (1-g_i)*H_i (direct read out + gate)

Sequence formulation. A record (or a training segment) is a sequence of beats
i = 1..T.  Beat i is described by
  x_i in R^W   morphology window (W = 128 samples @ 180 Hz, R peak at sample 45)
  r_i in R^6   patient-adaptive RR descriptor (needs R_{i-1}, R_i, R_{i+1})
Embeddings
  e_i = phi(x_i)              morphology CNN                  (R^d)
  u_i = psi(r_i)              rhythm MLP                      (R^d)
  z_i = LN(e_i + u_i)         beat token
Rhythm-context encoder rho (causal, banded):
  PHN-T : N_l pre-norm Transformer layers whose self-attention is restricted to the band
          j in [i-L+1, i] with a learned relative-position bias b_h(i-j)
  PHN-G : unidirectional GRU (recurrent state over the full history)
Cross-attention fusion (query = current beat, keys/values = last L context states):
  q_i = W_q [e_i ; u_i],   c_i = BandAttn(q_i, H_{i-L+1:i})
  g_i = sigmoid(W_g [e_i ; c_i]),   h_i = g_i * e_i + (1 - g_i) * c_i
Output: y_i = softmax(W_2 GELU(W_1 [h_i ; u_i]))
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MorphCNN(nn.Module):
    """phi: 4 conv blocks (16-32-64-64 channels) -> adaptive pool(4) -> linear(d)."""
    def __init__(self, d=64):
        super().__init__()
        def blk(ci, co, k):
            return [nn.Conv1d(ci, co, k, padding=k // 2, bias=False), nn.BatchNorm1d(co),
                    nn.ReLU(inplace=True), nn.MaxPool1d(2)]
        self.f = nn.Sequential(*blk(1, 16, 7), *blk(16, 32, 5), *blk(32, 64, 5), *blk(64, 64, 3),
                               nn.AdaptiveAvgPool1d(4))
        self.proj = nn.Linear(64 * 4, d)

    def forward(self, x):                                   # (N, W) -> (N, d)
        return self.proj(self.f(x.unsqueeze(1)).flatten(1))


def embed_beats(phi, X, valid, d):
    """Apply the beat CNN only to real (non-padded) beats so that BatchNorm statistics are
    not biased by padding; padded positions receive a zero embedding."""
    B, T, W = X.shape
    if valid is None or bool(valid.all()):
        return phi(X.reshape(B * T, W)).reshape(B, T, d)
    e = X.new_zeros(B, T, d)
    e[valid] = phi(X[valid])
    return e


class RRNet(nn.Module):
    def __init__(self, d=64, k=6):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(k, 32), nn.GELU(), nn.Linear(32, d))

    def forward(self, r):
        return self.f(r)


def band_mask(T, L, device):
    """allowed[i, j] = True iff 0 <= i - j <= L-1  (causal band of width L)."""
    i = torch.arange(T, device=device)
    d = i[:, None] - i[None, :]
    return (d >= 0) & (d < L), d.clamp(0, L - 1)


class BandAttention(nn.Module):
    """Multi-head attention restricted to a causal band of L beats with a learned
    relative-position bias b_h(delta), delta = i - j in {0..L-1}.
    Implemented with sliding windows: memory and time O(T L d) instead of O(T^2 d).
    Returns the output (B,T,d) and the attention weights (B,h,T,L), where window slot l
    corresponds to beat i-(L-1-l), i.e. slot L-1 is the current beat."""
    def __init__(self, dq, d, h, L, dropout=0.0):
        super().__init__()
        assert d % h == 0
        self.h, self.dh, self.L = h, d // h, L
        self.Wq = nn.Linear(dq, d); self.Wk = nn.Linear(d, d); self.Wv = nn.Linear(d, d)
        self.Wo = nn.Linear(d, d)
        self.bias = nn.Parameter(torch.zeros(h, L))          # bias[:, delta]
        self.drop = nn.Dropout(dropout)

    def forward(self, q_in, kv, key_valid):
        B, T, _ = kv.shape
        L, h, dh = self.L, self.h, self.dh
        q = self.Wq(q_in).view(B, T, h, dh).transpose(1, 2)                 # (B,h,T,dh)
        k = self.Wk(kv).view(B, T, h, dh).transpose(1, 2)
        v = self.Wv(kv).view(B, T, h, dh).transpose(1, 2)
        kw = F.pad(k, (0, 0, L - 1, 0)).unfold(2, L, 1)                     # (B,h,T,dh,L)
        vw = F.pad(v, (0, 0, L - 1, 0)).unfold(2, L, 1)
        s = torch.einsum('bhtd,bhtdl->bhtl', q, kw) / math.sqrt(dh)
        s = s + self.bias.flip(-1)[None, :, None, :]                        # slot l <-> delta = L-1-l
        ok = F.pad(key_valid, (L - 1, 0), value=False).unfold(1, L, 1)      # (B,T,L)
        ok = ok.clone(); ok[..., -1] = True                                  # a beat always sees itself
        s = s.masked_fill(~ok[:, None], float('-inf'))
        a = s.softmax(-1)
        o = torch.einsum('bhtl,bhtdl->bhtd', self.drop(a), vw)
        return self.Wo(o.transpose(1, 2).reshape(B, T, h * dh)), a


class DenseBandAttentionRef(nn.Module):
    """Reference O(T^2) implementation used only by test_audit.py to verify BandAttention."""
    def __init__(self, ba):
        super().__init__(); self.ba = ba

    def forward(self, q_in, kv, key_valid):
        ba = self.ba; B, T, _ = kv.shape
        q = ba.Wq(q_in).view(B, T, ba.h, ba.dh).transpose(1, 2)
        k = ba.Wk(kv).view(B, T, ba.h, ba.dh).transpose(1, 2)
        v = ba.Wv(kv).view(B, T, ba.h, ba.dh).transpose(1, 2)
        allowed, delta = band_mask(T, ba.L, kv.device)
        s = q @ k.transpose(-1, -2) / math.sqrt(ba.dh) + ba.bias[:, delta].unsqueeze(0)
        ok = allowed[None, None] & key_valid[:, None, None, :]
        ok = ok | torch.eye(T, dtype=torch.bool, device=kv.device)
        a = s.masked_fill(~ok, float('-inf')).softmax(-1)
        return ba.Wo((a @ v).transpose(1, 2).reshape(B, T, -1))


class BandTransformerLayer(nn.Module):
    """Pre-norm layer: z <- z + Attn(LN z); z <- z + FFN(LN z)."""
    def __init__(self, d, h, L, dropout=0.1):
        super().__init__()
        self.n1 = nn.LayerNorm(d); self.att = BandAttention(d, d, h, L, dropout)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, z, valid):
        y = self.n1(z)
        z = z + self.drop(self.att(y, y, valid)[0])
        return z + self.drop(self.ff(self.n2(z)))


class Head(nn.Module):
    def __init__(self, din, nc=4, hid=64, p=0.2):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(din, hid), nn.GELU(), nn.Dropout(p), nn.Linear(hid, nc))

    def forward(self, h):
        return self.f(h)


class PhysioHybridNet(nn.Module):
    """rhythm: 'transformer' (PHN-T) | 'gru' (PHN-G) | 'none' (no context encoder)
       fusion: 'xattn' (cross-attention + gate, proposed) | 'last' (use rho output directly)"""
    def __init__(self, L=16, d=64, rhythm='transformer', use_rr=True, fusion='xattn',
                 n_layers=2, n_heads=4, nc=4, dropout=0.1):
        super().__init__()
        self.L, self.d, self.rhythm, self.use_rr, self.fusion = L, d, rhythm, use_rr, fusion
        self.phi = MorphCNN(d)
        self.psi = RRNet(d) if use_rr else None
        self.ln = nn.LayerNorm(d)
        if rhythm == 'transformer':
            self.rho = nn.ModuleList([BandTransformerLayer(d, n_heads, L, dropout) for _ in range(n_layers)])
            self.lnH = nn.LayerNorm(d)
        elif rhythm == 'gru':
            self.rho = nn.GRU(d, d, batch_first=True)
        if fusion in ('xattn', 'xattn_nogate'):
            self.xatt = BandAttention(2 * d, d, n_heads, L, dropout)
        if fusion in ('xattn', 'last_gate'):
            self.gate = nn.Linear(2 * d, d)
        self.head = Head(d + (d if use_rr else 0), nc)

    def embed(self, X, R, valid=None):
        e = embed_beats(self.phi, X, valid, self.d)
        u = self.psi(R) if self.use_rr else torch.zeros_like(e)
        return e, u

    def context(self, z, valid):
        if self.rhythm == 'transformer':
            for lay in self.rho:
                z = lay(z, valid)
            return self.lnH(z)
        if self.rhythm == 'gru':
            return self.rho(z)[0]
        return z

    def forward(self, X, R, valid, return_attn=False):
        """X (B,T,W), R (B,T,6), valid (B,T) bool (False = padding at the end of short segments)."""
        e, u = self.embed(X, R, valid)
        z = self.ln(e + u)
        H = self.context(z, valid)
        if self.fusion == 'xattn':
            c, a = self.xatt(torch.cat([e, u], -1), H, valid)
            g = torch.sigmoid(self.gate(torch.cat([e, c], -1)))
            h = g * e + (1 - g) * c
            if return_attn:
                self.last_attn, self.last_gate = a.detach(), g.detach()
        elif self.fusion == 'xattn_nogate':
            h, a = self.xatt(torch.cat([e, u], -1), H, valid)
            if return_attn:
                self.last_attn = a.detach()
        elif self.fusion == 'last_gate':
            g = torch.sigmoid(self.gate(torch.cat([e, H], -1)))
            h = g * e + (1 - g) * H
            if return_attn:
                self.last_gate = g.detach()
        else:
            h = H
        return self.head(torch.cat([h, u], -1) if self.use_rr else h)


class CNNOnly(nn.Module):
    """B1: morphology CNN on the current beat only."""
    def __init__(self, d=64, nc=4):
        super().__init__(); self.d = d; self.phi = MorphCNN(d); self.head = Head(d, nc)

    def forward(self, X, R, valid, **k):
        return self.head(embed_beats(self.phi, X, valid, self.d))


class CNNRR(nn.Module):
    """B2: CNN morphology + RR descriptor of the current beat (feature concatenation)."""
    def __init__(self, d=64, nc=4):
        super().__init__(); self.d = d; self.phi = MorphCNN(d); self.psi = RRNet(d); self.head = Head(2 * d, nc)

    def forward(self, X, R, valid, **k):
        e = embed_beats(self.phi, X, valid, self.d)
        return self.head(torch.cat([e, self.psi(R)], -1))


class CNNLSTM(nn.Module):
    """B3: CNN per beat + RR -> unidirectional LSTM over the beat sequence (CNN-LSTM hybrid)."""
    def __init__(self, d=64, nc=4):
        super().__init__(); self.d = d
        self.phi = MorphCNN(d); self.psi = RRNet(d)
        self.lstm = nn.LSTM(2 * d, d, batch_first=True); self.head = Head(d, nc)

    def forward(self, X, R, valid, **k):
        e = embed_beats(self.phi, X, valid, self.d)
        return self.head(self.lstm(torch.cat([e, self.psi(R)], -1))[0])


MODELS = {
    'phn_t':     lambda L: PhysioHybridNet(L, rhythm='transformer'),
    'phn_g':     lambda L: PhysioHybridNet(L, rhythm='gru'),
    'cnn':       lambda L: CNNOnly(),
    'cnn_rr':    lambda L: CNNRR(),
    'cnn_lstm':  lambda L: CNNLSTM(),
    'cnn_trans': lambda L: PhysioHybridNet(L, rhythm='transformer', fusion='last'),   # B4 vanilla CNN-Transformer
    'abl_norr':  lambda L: PhysioHybridNet(L, rhythm='transformer', use_rr=False),
    'abl_noctx': lambda L: PhysioHybridNet(1, rhythm='none'),                          # no context (L=1)
    # version_3: 2x2 ablation of the fusion (A = cnn_trans, D = phn_t)
    'phn_t_nogate':   lambda L: PhysioHybridNet(L, rhythm='transformer', fusion='xattn_nogate'),  # B: cross attention, no gate
    'cnn_trans_gate': lambda L: PhysioHybridNet(L, rhythm='transformer', fusion='last_gate'),     # C: direct read out + gate
}


def build(name, L=16):
    return MODELS[name](L)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
