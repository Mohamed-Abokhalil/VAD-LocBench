"""Localization-faithful WS-VAD model.

    s(v,t) = combine( z_v ,  l~(v,t) )
    z_v      : video-level anomaly evidence (attention-pooled; drives cross-video ordering)
    l~(v,t)  : within-video localization logits, normalised per video (zero mean / unit std),
               so it carries NO video-level offset
    a(v,t)   : auxiliary snippet MIL head (classic top-k MIL, used for warm-up + teacher)

mode = 'mil'        -> s = sigmoid(a)                      (plain MIL baseline, same backbone)
mode = 'add'        -> s = sigmoid(z + beta * l~)          (calibrated additive logit form)
mode = 'mul'        -> s = sigmoid(z) * sigmoid(gamma*l~ + b)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x, mask, dim=-1):
    m = mask.float()
    return (x * m).sum(dim) / m.sum(dim).clamp_min(1.0)


def normalize_within(l, mask, kind="center"):
    """Per-video normalisation of localisation logits l [B,T] with valid mask [B,T]."""
    mu = masked_mean(l, mask)[:, None]
    lc = (l - mu) * mask
    if kind == "center":
        return lc
    if kind == "zscore":
        var = masked_mean(lc ** 2, mask)[:, None]
        return lc / (var + 1e-4).sqrt()
    raise ValueError(kind)


class LocalBlock(nn.Module):
    def __init__(self, d, heads, window, drop):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.window = window

    def forward(self, x, pad):  # pad: True = padded
        T = x.shape[1]
        idx = torch.arange(T, device=x.device)
        am = (idx[None, :] - idx[:, None]).abs() > self.window if self.window > 0 else None
        h = self.ln1(x)
        h, _ = self.attn(h, h, h, attn_mask=am, key_padding_mask=pad, need_weights=False)
        # padded queries whose whole window is padding produce NaN rows; zero them so that NaN never
        # propagates (0 * NaN) into valid positions of later layers
        h = h.masked_fill(pad[..., None], 0.0)
        x = (x + h).masked_fill(pad[..., None], 0.0)
        return x + self.ff(self.ln2(x))


class Encoder(nn.Module):
    def __init__(self, in_dim, d, layers, heads, window, drop, conv_k=3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(drop))
        self.conv = nn.Conv1d(d, d, conv_k, padding=conv_k // 2)
        self.blocks = nn.ModuleList([LocalBlock(d, heads, window, drop) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)

    def forward(self, x, mask):
        h = self.inp(x)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        for b in self.blocks:
            h = b(h, ~mask)
        return self.ln(h)


def feat_residual(x, mask, kind="center", win=16):
    """Remove the video-level (scene) component from snippet features.
    center: x_t - mean_t(x);  local: x_t - moving_average_{+-win}(x)  (both over valid snippets)."""
    m = mask[..., None].float()
    if kind == "center":
        mu = (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
        return (x - mu) * m
    if kind == "local":
        k = 2 * win + 1
        xs = F.avg_pool1d((x * m).transpose(1, 2), k, stride=1, padding=win, count_include_pad=False) * k
        ms = F.avg_pool1d(m.transpose(1, 2), k, stride=1, padding=win, count_include_pad=False) * k
        mu = (xs / ms.clamp_min(1)).transpose(1, 2)
        return (x - mu) * m
    raise ValueError(kind)


class LFNet(nn.Module):
    def __init__(self, in_dim=512, d=256, layers=2, heads=4, window=8, drop=0.1, mode="add",
                 norm="center", tmax=256, conv_k=3, l_input="shared", res_win=16, delta_in=False):
        super().__init__()
        self.mode, self.norm, self.l_input, self.res_win = mode, norm, l_input, res_win
        self.delta_in = delta_in
        if delta_in:
            in_dim = 2 * in_dim
        self.enc = Encoder(in_dim, d, layers, heads, window, drop, conv_k)
        self.enc_l = Encoder(in_dim, d, layers, heads, window, drop, conv_k) if l_input != "shared" else None
        self.head_a = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))   # MIL evidence
        self.head_l = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))   # localisation
        self.att = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))      # video pooling
        self.head_z = nn.Sequential(nn.Linear(2 * d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.cm_scale = nn.Parameter(torch.tensor(2.0))
        self.cm_bias = nn.Parameter(torch.tensor(-1.0))
        self.alpha_a = nn.Parameter(torch.tensor(0.0))

    def l_features(self, x, mask):
        if self.l_input in ("shared", "raw"):
            return x
        return feat_residual(x, mask, self.l_input, self.res_win)

    def encode(self, x, mask):
        """x [B,T,D], mask [B,T] bool valid -> (h, h_l)."""
        h = self.enc(x, mask)
        hl = h if self.enc_l is None else self.enc_l(self.l_features(x, mask), mask)
        return h, hl

    def heads(self, hh, mask):
        h, hl = hh
        a = self.head_a(h).squeeze(-1)
        l = self.head_l(hl).squeeze(-1)
        w = self.att(h).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(w, -1)
        pooled = torch.cat([(w[..., None] * h).sum(1), (h * mask[..., None]).max(1).values], -1)
        z = self.head_z(pooled).squeeze(-1)
        lt = normalize_within(l, mask, self.norm)
        at = normalize_within(a, mask, "center")
        return dict(a=a, l=l, lt=lt, at=at, z=z, att=w)

    def combine(self, out):
        if self.mode == "mil":
            return out["a"]                      # logits
        if self.mode == "add":
            return out["z"][:, None] + F.softplus(self.beta) * out["lt"]
        if self.mode == "za":     # factorised: video evidence z + within-video centred MIL map
            return out["z"][:, None] + F.softplus(self.beta) * out["at"]
        if self.mode == "add2":   # also uses the centred MIL evidence map
            return out["z"][:, None] + F.softplus(self.beta) * out["lt"] + F.softplus(self.alpha_a) * out["at"]
        if self.mode == "mul":
            # return a logit-like monotone transform: log(sigmoid(z)*sigmoid(.)) is fine for ranking;
            # keep probability for losses
            return torch.logit((torch.sigmoid(out["z"])[:, None] *
                                torch.sigmoid(F.softplus(self.gamma) * out["lt"] + self.bias)).clamp(1e-6, 1 - 1e-6))
        raise ValueError(self.mode)

    @staticmethod
    def add_delta(x, mask):
        """concat [x_t, x_t - x_{t-1}] (first step: zero delta; padded steps zeroed)."""
        d = torch.zeros_like(x)
        d[:, 1:] = x[:, 1:] - x[:, :-1]
        d = d * (mask[..., None] & torch.cat([mask[:, :1] & False, mask[:, :-1]], 1)[..., None])
        return torch.cat([x, d], -1)

    def forward(self, x, mask):
        if self.delta_in:
            x = self.add_delta(x, mask)
        out = self.heads(self.encode(x, mask), mask)
        out["s_logit"] = self.combine(out)
        return out

    @torch.no_grad()
    def infer_video(self, feat, chunk=256):
        """Full-length inference: encode in chunks of `chunk` snippets (as VadCLIP), then compute the
        video head and the per-video normalisation over the WHOLE video. feat [T,D] tensor."""
        T = feat.shape[0]
        mfull = torch.ones(1, T, dtype=torch.bool, device=feat.device)
        if self.delta_in:
            feat = self.add_delta(feat[None], mfull)[0]
        featl = self.l_features(feat[None], mfull)[0]          # residual over the WHOLE video
        hs, hls = [], []
        for s in range(0, T, chunk):
            n = min(chunk, T - s)
            m = torch.zeros(1, chunk, dtype=torch.bool, device=feat.device); m[0, :n] = True
            x = torch.zeros(1, chunk, feat.shape[1], device=feat.device); x[0, :n] = feat[s:s + n]
            hs.append(self.enc(x, m)[0, :n])
            if self.enc_l is not None:
                xl = torch.zeros_like(x); xl[0, :n] = featl[s:s + n]
                hls.append(self.enc_l(xl, m)[0, :n])
        h = torch.cat(hs)[None]
        hl = h if self.enc_l is None else torch.cat(hls)[None]
        out = self.heads((h, hl), mfull)
        out["s_logit"] = self.combine(out)
        return {k: v[0] if v.dim() > 1 else v for k, v in out.items()}
