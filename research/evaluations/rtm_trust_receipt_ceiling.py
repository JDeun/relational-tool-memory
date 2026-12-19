"""R1811. Certify upper bounds for joint gains without inspecting outcomes."""

import json

import numpy as np
import rtm_trust_receipt_commitment as seal
import torch


def gains(p, e):
    # Loss contrast after integrating the two deliveries of the same event.
    names = seal.score.NAMES
    assert p.shape[:2] == (len(names), 2)
    values = []
    for y in (0.0, 1.0):
        loss = (1 - e) * (p[:, 0] - y) ** 2 + e * (p[:, 1] - y) ** 2
        values.append(loss - loss[names.index("internal")])
    return {
        f"{e}:{name}": np.stack([v[i].ravel() for v in values])
        for i, name in enumerate(names)
        if name != "internal"
    }


def upper(rows, w):
    assert np.isfinite(w).all() and w.min() >= 0 and abs(w.sum() - 1.0) < 1e-12
    return float(np.maximum(w @ rows[:, 0], w @ rows[:, 1]).mean())


def certificate(values, iterations=2048):
    names = tuple(values)
    rows = np.stack(list(values.values()))
    assert rows.ndim == 3 and rows.shape[1] == 2 and np.isfinite(rows).all()
    singleton = np.max(rows, axis=1).mean(-1)
    first = int(singleton.argmin())
    best = float(singleton[first])
    weights = np.eye(len(names))[first]
    # Iterative play only suggests weights. Recompute the witness from scratch.
    freq = weights.copy()
    costs = np.zeros(len(names))
    total = rows[first].copy()
    columns = np.arange(rows.shape[-1])
    for _ in range(iterations):
        y = (total[1] > total[0]).astype(int)
        costs += rows[:, y, columns].mean(1)
        j = int(costs.argmin())
        freq[j] += 1
        total += rows[j]
        candidate = np.max(total, axis=0).mean() / freq.sum()
        if candidate < best:
            best = float(candidate)
            weights = freq / freq.sum()
    bound = upper(rows, weights)
    assert abs(bound - best) < 1e-12 and bound <= singleton.min() + 1e-12
    # Add a conservative floating-point allowance before comparing to the gate.
    return {
        "single": dict(zip(names, singleton.tolist(), strict=True)),
        "weights": {k: float(v) for k, v in zip(names, weights, strict=True) if v > 0},
        "upper": bound,
        "infeasible": bound + 1e-10 < 0.0005,
    }


def report():
    items, key, _, p, _ = seal.load()
    matched = np.array([t["matched"] for t in items], dtype=bool).ravel()
    out = {}
    for phase, start in (("usual", 0), ("shifted", 128)):
        idx = np.flatnonzero(matched[start : start + 128]) + start
        assert len(idx) == 64
        blocks = {
            str(e): gains(q[:, :, idx], e)
            for e, q in zip(seal.score.tool.RATES, p, strict=True)
        }
        combined = {k: v for sub in blocks.values() for k, v in sub.items()}
        out[phase] = {k: certificate(v) for k, v in blocks.items()}
        joint = certificate(combined)
        # Each single-rate certificate also bounds the minimum across all rates.
        out[phase]["joint"] = min(
            [joint, *out[phase].values()], key=lambda v: v["upper"]
        )
    return {
        "run": 1811,
        "seal": key,
        "threshold": 0.0005,
        "eventsPerPanel": 448,
        "newTargets": 0,
        "panels": out,
        "infeasible": any(r["joint"]["infeasible"] for r in out.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), allow_nan=False, indent=2, sort_keys=True))
