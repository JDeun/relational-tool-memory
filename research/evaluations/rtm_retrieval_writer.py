"""Answer-token residual using a frozen three-feature retrieval fit."""

import rtm_prefix_intervene as middle
import torch
from torch.nn import functional as F


def signal(alpha, mask, n, coeff):
    if (
        n < 1
        or n > 4
        or not mask[:, : n + 1].all()
        or mask[:, -1].any()
        or (mask[:, 1:] & ~mask[:, :-1]).any()
        or coeff.shape != (len(mask), 3)
        or not torch.isfinite(coeff).all()
        or alpha[~mask].any()
    ):
        raise ValueError("Invalid active span or coefficient")
    end = mask.sum(-1)
    a = torch.atanh(alpha.double().clamp(-1 + 1e-6, 1 - 1e-6))
    content = a[:, n:].sum(1) / (end - n)
    bias = a[:, :n].mean(1)
    terminal = a[torch.arange(len(a)), end - 1]
    return (torch.stack([content, bias, terminal], dim=1) * coeff.double()).sum(1)


def writer(theta, header, saved, *, scale=0.05):
    if scale not in (0.05, 0.20):
        raise ValueError("Unregistered amplitude")

    def make(rows, ids, active):
        n = len(header)
        if not torch.equal(ids[:, :n], header.expand(len(ids), n)):
            raise ValueError("Changed header")
        allowed = torch.zeros_like(active)
        allowed[:, -1] = True
        first = None

        def apply(h, keys, value, mask):
            nonlocal first
            alpha = middle.core.read_weights(h, keys, mask)
            z = signal(alpha, mask, n, theta[rows])
            if first is None:
                first = z.clone()
                if torch.isnan(saved[rows]).all():
                    saved[rows] = first
                elif not (
                    torch.equal(first, saved[rows]) or torch.equal(first, -saved[rows])
                ):
                    raise ValueError("Nonrepeatable signal")
            elif not (torch.equal(first, z) or torch.equal(first, -z)):
                raise ValueError("Inconsistent reversal")
            last = h[:, -1].float()
            amp = scale * torch.tanh(z).float() * last.norm(dim=-1)
            out = h.clone()
            out[:, -1] = (last + amp[:, None] * F.normalize(value.float(), dim=-1)).to(
                h.dtype
            )
            return out, alpha

        return apply, allowed

    return make


def attend(net, tok, name, text, labels):
    x = dict(text)
    for model in ("qwen", "gemma"):
        w = x.pop(model + "Theta")
        h = x.pop(model + "Header")
        if model == name:
            theta = torch.as_tensor(w, dtype=torch.float64)
            header = torch.as_tensor(h, dtype=torch.long)
    if theta.shape != (224, 3):
        raise ValueError("One fit per display")
    saved = torch.full((224,), torch.nan, dtype=torch.float64)
    m, v = middle.attend(
        net, tok, name, x, labels, make_writer=writer(theta, header, saved)
    )
    if not torch.isfinite(saved).all():
        raise ValueError("Missing signal")
    return {**m, "write": "answer prompt token only"}, {**v, "signal": saved.numpy()}
