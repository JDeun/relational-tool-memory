"""Explicit probability-space reference for a single causal attention read."""

from math import sqrt

import torch


def _validate(q, k, v, spans, last, policy):
    if not isinstance(policy, str) or policy not in (
        "target",
        "other",
        "balanced",
        "unchanged",
    ):
        raise ValueError("Unknown attention policy")
    if not all(isinstance(x, torch.Tensor) for x in (q, k, v, spans, last)):
        raise ValueError("Expected tensor inputs")
    if q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("Expected queries and grouped keys and values")
    b, h, t, d = q.shape
    g = k.shape[1]
    if min(b, h, t, d, g) <= 0 or h % g or k.shape != (b, g, t, d):
        raise ValueError("Incompatible grouped head layout")
    if q.dtype not in (torch.float32, torch.float64) or any(
        x.dtype != q.dtype or x.device != q.device or not torch.isfinite(x).all()
        for x in (q, k, v)
    ):
        raise ValueError("Expected finite colocated FP32 or FP64 inputs")
    if (
        spans.shape != (b, 2, 2)
        or last.shape != (b,)
        or any(x.dtype != torch.long or x.device != q.device for x in (spans, last))
    ):
        raise ValueError("Expected two report intervals and a last query per row")
    for intervals, end in zip(spans.tolist(), last.tolist(), strict=True):
        (a, b1), (c, d1) = sorted(intervals)
        if not 0 <= a <= b1 < c <= d1 < end < t:
            raise ValueError("Reports must be disjoint and strictly before the query")


def reference(q, k, v, spans, last, policy):
    """Return original and rerouted reads plus original masses in supplied order.

    The two intervals include both endpoints. Adjacent query heads share a
    key/value group. Evaluate in FP64 and return each tensor in the input dtype.
    """
    _validate(q, k, v, spans, last, policy)
    batch, heads, _, width = q.shape
    per_group = heads // k.shape[1]
    original, changed, masses = [], [], []
    for row in range(batch):
        end = int(last[row])
        report = [slice(i, j + 1) for i, j in spans[row].tolist()]
        for head in range(heads):
            group = head // per_group
            keys = k[row, group, : end + 1].double()
            values = v[row, group, : end + 1].double()
            query = q[row, head, end].double()
            logits = torch.mv(keys, query) / sqrt(width)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite causal attention logits")
            prior = torch.softmax(logits, dim=0)
            mass = torch.stack([prior[region].sum() for region in report])
            moved = prior.clone()
            if policy != "unchanged":
                total = mass.sum()
                for index, region in enumerate(report):
                    if policy == "balanced":
                        share = total / 2
                    elif index == (1 if policy == "other" else 0):
                        share = total
                    else:
                        moved[region] = 0
                        continue
                    # A recipient can have zero probability in the global
                    # softmax even when its internal proportions are defined.
                    moved[region] = share * torch.softmax(logits[region], dim=0)
            original.append(prior @ values)
            changed.append(moved @ values)
            masses.append(mass)
    outputs = tuple(
        torch.stack(items).reshape(batch, heads, -1).to(q.dtype)
        for items in (original, changed, masses)
    )
    if not all(torch.isfinite(x).all() for x in outputs):
        raise ValueError("Nonfinite attention read or mass")
    return outputs
