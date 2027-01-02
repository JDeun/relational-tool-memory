"""Eight aligned score traces, without accessing test outcomes."""

import numpy as np
import rtm_repair_memodaydory_tangent_fit as fit
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_tangent_rotate import reference

ARMS = ("plain", "turn", "reverse", "residual", "axis", "vote", "inflate", "fit")
DIRECT = ("plain", "residual", "vote", "inflate", "fit")
REQUIRED = 12


def _rotate(h, heads, vector, a, serial):
    if not serial:
        return fit.turn(h, heads, vector, a)
    z = reference(
        h.numpy().reshape(-1, 8), heads[0].numpy(), vector.numpy(), a.numpy().flatten()
    )
    return torch.from_numpy(z).reshape_as(h)


def _shift(scores, amount):
    out = scores.clone()
    out[..., 1:] += amount
    return out


@torch.no_grad()
def forecast(h, params, *, serial=False):
    heads, relation, vector, coef = (
        params[k] for k in ("heads", "relation", "vector", "coef")
    )
    o, r, a = fit.evidence(h, heads, relation)
    moved = _rotate(h, heads, vector, a, serial)
    reversed_h = _rotate(h, heads, vector, -a, serial)
    axial = h + 0.05 * h.norm(dim=-1, keepdim=True) * a[..., None] * F.normalize(
        heads[0, :-1], dim=0
    )
    x = fit.states(h, serial=serial)
    plain = fit.read(x, heads)

    def late(edited):
        z = fit.read(edited, heads)
        z[..., 0] = plain[..., 0]
        return z

    results = [plain]
    for item in (moved, reversed_h):
        results.append(late(fit.states(item, serial=serial)))
    results.append(late(x + (moved - h).unsqueeze(-2)))
    results.append(late(fit.states(axial, serial=serial)))
    results.append(_shift(plain, 0.4 * a[..., None]))
    results.append(_shift(plain, 0.4 * a[..., None].abs() * plain[..., 1:].sign()))
    features = fit.direct_features(h, plain, moved, a, heads)
    results.append(_shift(plain, (features * coef).sum(-1)))
    signals = torch.stack(results)
    if not torch.isfinite(signals).all() or not torch.allclose(
        plain[..., 0], o, atol=1e-12, rtol=1e-12
    ):
        raise ArithmeticError("Unexpected layer-42 decision path")
    if not torch.equal(signals[:, a == 0], plain[a == 0].expand(len(results), -1, -1)):
        raise ArithmeticError("Changed predictions off support")
    return {
        "signals": signals,
        "g": r,
        "a": a,
        "h": h,
        "moved": moved,
        "reverse": reversed_h,
    }


def probe(x, y, params):
    if x.shape != (fit.CHECKS, 2, 8) or y.shape != (fit.CHECKS, 2):
        raise ValueError("Expected independent check pairs")
    _, r, _ = fit.evidence(x, params["heads"], params["relation"])
    return r.sign() == y.prod(1)


def stack(records):
    return {k: torch.stack([r[k] for r in records]) for k in records[0]}


def capture():
    all_records = []
    for seed in fit.BASES:
        params = fit.history(seed)
        records = []
        for i, rate in enumerate(fit.RATES):
            x = fit.sample(seed + 3 + i, fit.SIZE, rate, observed=False)
            trial = forecast(x @ params["q"], params)
            check, y = fit.sample(seed + 6 + i, fit.CHECKS, rate)
            trial["probe"] = probe(check @ params["q"], y, params)
            records.append(trial)
        all_records.append({**params, **stack(records)})
    return {k: x.numpy() for k, x in stack(all_records).items()}


def recheck(signals, probe_hits):
    if (
        signals.shape[0] != len(ARMS)
        or probe_hits.shape != (fit.CHECKS,)
        or probe_hits.dtype != bool
    ):
        raise ValueError("Invalid recheck inputs")
    return (
        signals
        if probe_hits.sum() >= REQUIRED
        else np.broadcast_to(signals[:1], signals.shape)
    )
