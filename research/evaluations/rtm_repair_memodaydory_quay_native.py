"""QUAY. A value-only write in layer 5 changes subsequent multi-token routing.

Dense: rebuild 3072 coordinates at layers 5 and 6 (32 layer 6 neurons
are live, all other MLP contributions fixed at the no-write values).
Folded: dynamic norms and projections, no new full residual per history.
The small attention reader uses actual convolved layer 7 channels. It is
an adapter, not an implementation of the entire layer 7 recurrence.
"""

import math

import torch
from torch.nn import functional as F


def pack(x, basis, up, bias):
    return {
        "sq": x.square().sum(-1, keepdim=True),
        "cross": x @ basis,
        "gram": basis.T @ basis,
        "proj": x @ up.T,
        "product": up @ basis,
        "bias": bias,
        "width": x.shape[-1],
    }


def folded(p, i, delta, eps):
    # N,T,H with a per-token, history-dependent coefficient vector.
    shift = 2 * p["cross"][i] + delta @ p["gram"]
    sq = p["sq"][i] + (shift * delta).sum(-1, keepdim=True)
    inv = torch.rsqrt(sq.clamp_min(0) / p["width"] + eps)
    return (p["proj"][i] + delta @ p["product"].T) * inv + p["bias"]


def project(x, w, b, eps):
    norm = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return F.linear(x * norm, w, b)


def local(raw, taps):
    padded = F.pad(raw.transpose(1, 2), (3, 0))
    return F.silu((padded.unfold(2, 4, 1) * taps[:, None, :]).sum(-1).transpose(1, 2))


def body(pos, t):
    axis = torch.arange(t)[None, :]
    return (axis > pos[:, 0, None]) & (axis <= pos[:, 1, None])


def read(raw, pos, taps):
    mask = body(pos, raw.shape[1])
    channels = local(raw, taps)
    norm = channels.unflatten(-1, (3, -1))
    norm = norm * torch.rsqrt(norm.square().mean(-1, keepdim=True) + 1e-6)
    q, k, v = norm.unbind(-2)
    final = q[torch.arange(len(pos)), pos[:, 2]]
    score = ((q + final[:, None]) * k).sum(-1) / math.sqrt(2 * q.shape[-1])
    att = score.masked_fill(~mask, -torch.inf).softmax(-1)
    average = (norm.flatten(2) * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    summary = torch.cat([average, (att[..., None] * v).sum(1)], -1)
    return summary, channels, att


def panel(arrays, start=0, size=112):
    end = start + size

    def tensor(k):
        return torch.from_numpy(arrays[k])

    def part(k):
        return tensor(k)[start:end]

    row = torch.arange(size)
    pos = part("positions")
    x = part("base5").double()
    y = part("base6").double()
    if (
        x.shape != y.shape
        or len(x) != size
        or pos.shape != (size, 3)
        or not (
            (pos[:, 0] > 0)
            & (pos[:, 1] > pos[:, 0])
            & (pos[:, 2] > pos[:, 1])
            & (pos[:, 2] < x.shape[1])
        ).all()
    ):
        raise ValueError("Invalid segmented inputs")
    mask = body(pos, x.shape[1])
    text = torch.stack(
        [
            r
            for z in (x, y)
            for r in (
                (z * mask[..., None]).sum(1) / mask.sum(1, keepdim=True),
                z[row, pos[:, 1]],
            )
        ],
        1,
    )
    a = {
        k: tensor(k)
        for k in (
            "eps",
            "up6",
            "bias6",
            "proj7",
            "bias7",
            "taps",
            "basis5",
            "basis6",
            "scale",
        )
    }
    a.update({"x": x, "y": y, "pos": pos, "weights": part("weights"), "text": text})
    a["p5"] = pack(x, a["basis5"], a["up6"], a["bias6"])
    a["p6"] = pack(y, torch.cat((a["basis5"], a["basis6"]), 1), a["proj7"], a["bias7"])
    a["pre"] = project(x, a["up6"], a["bias6"], a["eps"]).relu().square()
    b = project(y, a["proj7"], a["bias7"], a["eps"])
    a["base"], a["channels"], a["att"] = read(b, pos, a["taps"])
    return a


def coefficients(a, i, offset, late):
    w = a["weights"][i, :, :, int(late)]
    return (w[..., None] * offset[:, None, None]).flatten(-2)


def compressed(a, i, offset, late):
    d = coefficients(a, i, offset, late)
    activ = folded(a["p5"], i, d, a["eps"]).relu().square()
    c = torch.cat((d, activ - a["pre"][i]), -1)
    raw = folded(a["p6"], i, c, a["eps"])
    return read(raw, a["pos"][i], a["taps"])


def explicit(a, i, offset, late):
    d = coefficients(a, i, offset, late)
    shift = d @ a["basis5"].T
    # Rebuild the unmodified selected rows in the same precision and shape.
    old = a["x"][i]
    x = old + shift

    def relu(z):
        return project(z, a["up6"], a["bias6"], a["eps"]).relu().square()

    y = a["y"][i] + shift + (relu(x) - relu(old)) @ a["basis6"].T
    raw = project(y, a["proj7"], a["bias7"], a["eps"])
    return (*read(raw, a["pos"][i], a["taps"]), x, y)
