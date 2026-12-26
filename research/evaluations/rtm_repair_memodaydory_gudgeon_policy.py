"""GUDGEON. Fit source selection and sequential checks without held-out outcomes."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import product

import numpy as np
import rtm_repair_memodaydory_bridle as br
import torch
from rtm_repair_memodaydory_gaff_ops import unit
from torch.nn import functional as F

COST = Fraction(1, 64)


def checks(drift, calibration):
    """Infer the joint error law. An observation of drift never supplies an answer."""
    rows = Counter(tuple(row) for row in calibration)
    if any(len(t) != 3 or set(t) - {0, 1} for t in rows):
        raise ValueError("Calibration expects binary stimuli and two signals")
    totals = [sum(m for (s, _, _), m in rows.items() if s == a) for a in (0, 1)]
    if min(totals) <= 0:
        raise ValueError("Both stimuli must be measured")
    prior = (1 - drift, drift)

    def mass(i, a, b):
        return prior[i] * Fraction(rows[i, a, b], totals[i])

    joint = [[mass(i, a, b) for i in (0, 1)] for a, b in product((0, 1), repeat=2)]

    def decision(pair):
        return int(pair[1] > pair[0])

    first = [[joint[2 * a][i] + joint[2 * a + 1][i] for i in (0, 1)] for a in (0, 1)]
    ask1 = int(first[0][1] + first[1][0] < drift)
    ask2 = []
    for a, pair in enumerate(first):
        recovered = sum(max(joint[2 * a + b]) for b in (0, 1)) - max(pair)
        ask2.append(int(ask1 and recovered > sum(pair) * COST))
    single = list(map(decision, first))
    always = list(map(decision, joint))
    adaptive = [
        always[i] if ask2[i // 2] else single[i // 2] if ask1 else 0 for i in range(4)
    ]
    return [ask1, *ask2, *single, *always, *adaptive]


def memory(history):
    table = []
    for events, refs, cal in zip(
        history["events"], history["refs"], history["cal"], strict=True
    ):
        modes = []
        for observations, ref in zip(events, refs, strict=True):
            rel = br.infer(observations, ref)
            if rel is None or rel.table not in (br.A, br.B) or not rel.tested:
                raise ValueError("Missing calibration intervention")
            modes.append([int(rel.table == br.B), rel.sign, *checks(rel.drift, cal)])
        table.append(modes)
    result = np.asarray(table, dtype=np.int64)
    if result.shape != (8, 2, 15):
        raise ValueError("Malformed memory")
    return result[np.asarray(history["tools"], dtype=np.int64)]


def revise(history):
    out = deepcopy(history)
    for field in ("events", "refs"):
        out[field][0][0] = deepcopy(history[field][0][1])
    return out


def local_context(x, mask):
    """Return unit values, with the mean of up to four preceding visible tokens."""
    z = unit(x) * mask[..., None]
    prev = F.pad(z.cumsum(dim=1), (0, 0, 1, 0))[:, :-1]
    sums = prev - F.pad(prev, (0, 0, 4, 0))[:, : prev.size(1)]
    cnt = F.pad(mask.long().cumsum(1), (1, 0))[:, :-1]
    n = cnt - F.pad(cnt, (4, 0))[:, : cnt.size(1)]
    return z, sums / n.clamp_min(1)[..., None]


def predict(x, c, mask, q, v):
    # Both sources have one shared value direction. Final edits have two probes.
    k = (x @ q[0] + c @ q[1]).masked_fill(~mask[..., None], -torch.inf)
    p = k.softmax(1)
    z = x @ v[:, [0, 0, 1, 2]]
    return (p * z).sum(1), p.transpose(1, 2)


def train(x, mask, parts):
    """Full-batch training on the first split. No validation-based epoch choice."""
    n = len(parts)
    z, c = local_context(x[:n], mask[:n])
    q = x.new_zeros((2, x.size(2), 4), requires_grad=True)
    v = x.new_zeros((x.size(2), 3), requires_grad=True)
    with torch.enable_grad():
        opt = torch.optim.Adam((q, v), lr=0.05, foreach=False)
        for _ in range(48):
            opt.zero_grad()
            logits, _ = predict(z, c, mask[:n], q, v)
            F.binary_cross_entropy_with_logits(logits, parts).backward()
            opt.step()
    values = []
    weights = []
    for i in range(0, len(x), 32):
        rows = slice(i, i + 32)
        logits, p = predict(
            *local_context(x[rows], mask[rows]), mask[rows], q.detach(), v.detach()
        )
        values.append(torch.tanh(logits / 2))
        weights.append(p)
    return torch.cat(values), torch.cat(weights), q.detach(), v.detach()


def distinct(p, mask):
    """Find the highest scoring distinct pair without creating a T x T matrix."""
    if (mask.sum(1) < 2).any():
        raise ValueError("Insufficient visible tokens")
    val = p[:, :2].masked_fill(~mask[:, None], -torch.inf)
    # Stable ties. Either use the best B except the best A, or conversely.
    i, j = val.argmax(-1).unbind(-1)
    a, b = val.unbind(1)
    row = torch.arange(len(p))
    skip_i = b.clone()
    skip_i[row, i] = -torch.inf
    skip_j = a.clone()
    skip_j[row, j] = -torch.inf
    ix = skip_j.argmax(-1)
    jx = skip_i.argmax(-1)
    take1 = a[row, i] + b[row, jx] >= a[row, ix] + b[row, j]
    return torch.stack((torch.where(take1, i, ix), torch.where(take1, jx, j)), 1)
