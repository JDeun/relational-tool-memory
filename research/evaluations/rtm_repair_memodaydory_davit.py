"""DAVIT. Synthetic signed writes before MLP 3 and linear attention 4.

All predictions are hidden-state projections along the fixed, positive
value direction. Reversals affect only the write, never the readout axis.
"""

import json
import math
from typing import NamedTuple

import torch
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(994001, 994009)
TOL = 1e-9
LEVELS = range(-3, 4)  # integer numerators, denominator 3


class Trace(NamedTuple):
    written: torch.Tensor
    layer3: torch.Tensor
    layer4: torch.Tensor
    last: torch.Tensor
    mean: torch.Tensor


def _maximum(x):
    if not torch.isfinite(x).all():
        raise ArithmeticError("Nonfinite DAVIT tensor")
    return x.abs().max().item()


def read(net, h, m, key=1, value=1):
    if h.dtype != torch.float64 or h.ndim != 3 or h.size(-1) != 8 or h.size(1) < 2:
        raise ValueError("Expected double [rows, length>=2, 8]")
    k = h.new_tensor([1, -1] * 4) / math.sqrt(8)
    v = h.new_tensor([1, 1, -1, -1] * 2) / math.sqrt(8)
    old = h[:, :-1]
    norm = old.norm(dim=-1, keepdim=True)
    unit = old / torch.where(norm > 0, norm, torch.ones_like(norm))
    gate = torch.tanh(math.sqrt(8) * (unit @ (key * k))).unsqueeze(-1)
    strength = torch.as_tensor(m, dtype=h.dtype, device=h.device).reshape(-1, 1, 1)
    written = h.clone()
    written[:, :-1] += 0.5 * strength * norm * gate * (value * v)
    layer3 = net.layer(written, 3)
    layer4 = net.layer(layer3, 4)
    return Trace(written, layer3, layer4, layer4[:, -1] @ v, layer4.mean(dim=1) @ v)


def _compare(a, b, mask=slice(None)):
    err = max(_maximum(x[mask] - y[mask]) for x, y in zip(a, b, strict=True))
    if err > TOL:
        raise ArithmeticError("Signed-write control mismatch")
    return err


def _prefix(net, ids):
    h = net.w["model.embed_tokens.weight"][ids]
    for j in range(3):
        h = net.layer(h, j)
    return h


def metrics(values):
    """Tensor rows correspond to levels -3,...,3, columns to examples."""
    if values.ndim != 2 or values.size(0) != 7:
        raise ValueError("Expected all seven levels")
    _maximum(values)
    base = values[3]
    pos = values[4:] - base
    neg = values[:3].flip(0) - base
    opposed = (pos.sign() != neg.sign()) & (pos.abs() > TOL) & (neg.abs() > TOL)
    m = values.new_tensor([-2, -1, 1, 2])[:, None] / 3
    # The zero anchor cancels in the comparison of effects.
    approx = 0.5 * m * (pos[-1] - neg[-1]) + 0.5 * m.square() * (pos[-1] + neg[-1])
    actual = values[[1, 2, 4, 5]] - base
    err = (actual - approx).abs()
    mismatch = actual.sign() != approx.sign()
    return {
        "pairs": opposed.numel(),
        "opposite": int(opposed.sum()),
        "oppositeByMagnitude": opposed.sum(dim=1).tolist(),
        "oppositeRaw": int(((pos.sign() * neg.sign()) < 0).sum()),
        "nonzeroLevels": pos.numel() + neg.numel(),
        "changed": int((pos.abs() > TOL).sum() + (neg.abs() > TOL).sum()),
        "maxChange": _maximum(values - base),
        "intermediate": actual.numel(),
        "quadraticErrors": int((err > TOL).sum()),
        "maxQuadraticError": _maximum(err),
        "effectSignMismatches": int(mismatch.sum()),
        "effectSignMismatchesAboveTolerance": int(
            (mismatch & (actual.abs() > TOL) & (approx.abs() > TOL)).sum()
        ),
    }


@torch.inference_mode()
def audit(net, ids):
    h = _prefix(net, ids)
    table = {i: read(net, h, i / 3) for i in LEVELS}
    controls = {}

    def check(name, a, b, mask=slice(None)):
        controls[name] = max(controls.get(name, 0.0), _compare(a, b, mask))

    target = torch.arange(len(h), device=h.device) % 2 == 0
    for i, trace in table.items():
        m = i / 3
        if (
            not torch.equal(trace.written[:, -1], h[:, -1])
            or _maximum(trace.layer3[:, -1] - table[0].layer3[:, -1]) > TOL
        ):
            raise ArithmeticError("Last token directly modified before layer 4")
        check("keyReversed", read(net, h, m, key=-1), table[-i])
        check("valueReversed", read(net, h, m, value=-1), table[-i])
        check("bothReversed", read(net, h, m, key=-1, value=-1), trace)
        mixed = read(net, h, target.to(h.dtype) * m)
        check("unrelated", mixed, table[0], ~target)
        check("related", mixed, trace, target)
        if i:
            for j in (0, i, 0, i):
                check("replay", read(net, _prefix(net, ids), j / 3), table[j])
    last_delta = torch.stack(
        [t.layer4[:, -1] - table[0].layer4[:, -1] for t in table.values()]
    )
    return {
        "controlsMaxAbsError": controls,
        "lastStateChanges": int((last_delta.abs().amax(-1) > TOL).sum()),
        "lastStateMaxChange": _maximum(last_delta),
        "last": metrics(torch.stack([t.last for t in table.values()])),
        "mean": metrics(torch.stack([t.mean for t in table.values()])),
    }


def _pool(items):
    first = items[0]
    if isinstance(first, dict):
        return {k: _pool([x[k] for x in items]) for k in first}
    if isinstance(first, list):
        return [sum(row) for row in zip(*items, strict=True)]
    return max(items) if isinstance(first, float) else sum(items)


def report():
    trials = {}
    for seed in SEEDS:
        cfg, w, ids = fixture(seed, rows=8, length=12)
        trials[str(seed)] = audit(Dory(cfg, w, backend=recurrent), ids)
    pooled = _pool(list(trials.values()))
    allowed = (
        pooled["lastStateChanges"] > 0
        and pooled["last"]["changed"] > 0
        and pooled["last"]["quadraticErrors"] + pooled["mean"]["quadraticErrors"] > 0
        and pooled["mean"]["opposite"] > 0
    )
    return {
        "seeds": len(trials),
        "rows": len(trials) * 8,
        "bySeed": trials,
        "pooled": pooled,
        "diagnosticAllowed": allowed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
