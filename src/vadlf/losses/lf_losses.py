"""Losses for localization-faithful training."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def topk_mean(x, mask, k):
    """x [B,T]; k [B] long; mean of top-k valid entries."""
    xm = x.masked_fill(~mask, -1e4)
    srt = xm.sort(-1, descending=True).values
    ar = torch.arange(x.shape[1], device=x.device)[None]
    sel = (ar < k[:, None]).float()
    return (srt * sel).sum(-1) / k.float()


def mil_bce(logits, mask, y, k_div=16):
    k_div = max(1, int(k_div))
    L = mask.sum(-1)
    k = (L // k_div + 1).clamp_max(L)
    return F.binary_cross_entropy_with_logits(topk_mean(logits, mask, k), y.float())


def intra_rank(l, mask, q, y, pos_frac=0.1, neg_frac=0.5, tau=1.0, n_pairs=64, gap=0.0):
    """Within-video pairwise logistic ranking for ANOMALOUS videos.
    q: teacher within-video scores [B,T] (no grad) used to pick pseudo-positives (top pos_frac)
    and pseudo-negatives (bottom neg_frac). Returns mean softplus(-(l_p - l_n)/tau)."""
    idx = (y == 1).nonzero().flatten()
    if idx.numel() == 0:
        return l.sum() * 0
    losses = []
    for b in idx.tolist():
        Lb = int(mask[b].sum())
        if Lb < 4:
            continue
        qb = q[b, :Lb]
        order = qb.argsort(descending=True)
        npos = max(1, int(round(pos_frac * Lb)))
        nneg = max(1, int(round(neg_frac * Lb)))
        P = order[:npos]; N = order[-nneg:]
        if gap > 0:
            # drop negatives within `gap` snippets of any positive (boundary ambiguity)
            d = (N[:, None] - P[None, :]).abs().min(1).values
            N = N[d > gap] if (d > gap).any() else N
        pi = P[torch.randint(len(P), (n_pairs,), device=l.device)]
        ni = N[torch.randint(len(N), (n_pairs,), device=l.device)]
        losses.append(F.softplus(-(l[b, pi] - l[b, ni]) / tau).mean())
    return torch.stack(losses).mean() if losses else l.sum() * 0


def normal_flat(lt, mask, y, k_div=16, margin=0.0):
    """Normal videos: top-k of the within-normalised map should not stick out (no false peaks)."""
    idx = (y == 0)
    if idx.sum() == 0:
        return lt.sum() * 0
    L = mask[idx].sum(-1)
    k = (L // k_div + 1).clamp_max(L)
    return F.relu(topk_mean(lt[idx], mask[idx], k) - margin).mean()


def tv(lt, mask):
    d = (lt[:, 1:] - lt[:, :-1]).abs() * (mask[:, 1:] & mask[:, :-1])
    return d.sum() / mask.sum().clamp_min(1)


def centered_mil(lt, mask, y, scale, bias, k_div=16, bottom=False):
    """Centered MIL: lt is zero-mean per video, so the bag score topk(lt) measures how much the most
    salient snippets stand out from their OWN video. Anomalous videos -> high, normal videos -> low.
    Optional 'bottom' term: in anomalous videos the top-k should exceed the bottom-k by a margin."""
    L = mask.sum(-1)
    k = (L // k_div + 1).clamp_max(L)
    top = topk_mean(lt, mask, k)
    loss = F.binary_cross_entropy_with_logits(scale * top + bias, y.float())
    if bottom:
        bot = -topk_mean(-lt, mask, k)
        gap = top - bot
        loss = loss + (F.softplus(1.0 - gap) * y).sum() / y.sum().clamp_min(1)
    return loss


def bottom_neg(logits, mask, y, frac=0.3):
    """Hard negatives inside ANOMALOUS videos: the lowest `frac` of snippets (by current score, no grad
    for selection) are pushed towards normal."""
    idx = (y == 1)
    if idx.sum() == 0:
        return logits.sum() * 0
    lg, mk = logits[idx], mask[idx]
    L = mk.sum(-1)
    k = (L.float() * frac).long().clamp_min(1)
    srt = lg.masked_fill(~mk, 1e4).sort(-1).values          # ascending, padded at end
    sel = (torch.arange(lg.shape[1], device=lg.device)[None] < k[:, None]).float()
    return (F.softplus(srt) * sel).sum() / sel.sum()          # BCE with target 0 on bottom snippets


def pseudo_bce(logits, mask, y, q, hi=0.7, lo=0.2):
    """Snippet-level self-training: teacher probs q [B,T]. Anomalous videos: q>=hi -> 1, q<=lo -> 0;
    normal videos: all valid snippets -> 0."""
    tgt = torch.full_like(logits, -1.0)
    an = (y == 1)[:, None]
    tgt = torch.where(an & (q >= hi), torch.ones_like(tgt), tgt)
    tgt = torch.where(an & (q <= lo), torch.zeros_like(tgt), tgt)
    tgt = torch.where(~an, torch.zeros_like(tgt), tgt)
    w = ((tgt >= 0) & mask).float()
    if w.sum() == 0:
        return logits.sum() * 0
    l = F.binary_cross_entropy_with_logits(logits, tgt.clamp_min(0), reduction="none")
    # balance positives / negatives
    pos = (tgt == 1).float() * w; neg = (tgt == 0).float() * w
    return (l * pos).sum() / pos.sum().clamp_min(1) + (l * neg).sum() / neg.sum().clamp_min(1)
