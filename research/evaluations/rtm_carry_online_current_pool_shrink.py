"""R2552–2554. Separate direction from magnitude of individual trust adjustments."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_audit as audit
import torch

trial = audit.trial
seal = trial.seal


def optimum(pairs):
    """Maximize the lower envelope, including intersections and endpoints."""
    v = np.array(pairs, dtype=float)
    assert v.ndim == 2 and v.shape[1] == 2 and np.isfinite(v).all()
    a, b = v.T
    assert (b >= 0).all() and not a[b == 0].any()
    choices = [0.0, 1.0]
    for i, (u, w) in enumerate(v):
        if w > 0:
            choices.append(u / (2 * w))
        for prev, z in v[:i]:
            if w != z:
                choices.append((u - prev) / (w - z))
    x = np.unique(np.clip(choices, 0, 1))
    values = np.min(x[:, None] * (a - x[:, None] * b), axis=1)
    i = int(values.argmax())
    assert bool(values[i] > 0) == bool(a.min() > 0)
    return {
        "positive": bool(a.min() > 0),
        "lambda": float(x[i]),
        "gain": float(values[i]),
        "nonpositive": int((a <= 0).sum()),
        "zero": int((b == 0).sum()),
    }


def terms(base, d, y, mask):
    def average(r):
        per_step = np.einsum("hpt,p->ht", r, trial.W)
        return float(per_step[mask].mean())

    a = 2 * average((y - base) * d)
    b = average(d**2)
    for factor in (0.0, 0.25, 0.5, 1.0):
        actual = average((y - base) ** 2 - (y - (base + factor * d)) ** 2)
        assert abs(actual - factor * (a - factor * b)) < 1e-12
    return a, b


def report():
    summary = json.loads(audit.RESULT.read_text())
    assert summary["seal"] == audit.KEY and audit.snapshot() > 0
    items = seal.panel.b.fresh.read(seal.panel.PATH)["entries"]
    outcomes = [
        trial.decode(
            item, seal.panel.b.fresh.read(seal.target(item["version"])), audit.KEY
        )
        for item in items
    ]
    y, phase = (np.concatenate(group) for group in zip(*outcomes, strict=True))
    matched = np.array([e["matched"] for e in items], bool).reshape(-1, 1)
    with np.load(seal.frozen.PATH) as f:
        pred = dict(
            zip(f["names"].tolist(), np.moveaxis(f["forecast"], 1, 0), strict=True)
        )
    base = pred["group"]
    rows = {}
    for name, p in pred.items():
        if name in ("group", "none", "full"):
            continue
        records = {}
        for env, s in [("usual", slice(0, 128)), ("shifted", slice(128, None))]:
            for t, schedule in enumerate(seal.frozen.SCHEDULES):
                candidates = summary["rows"][env][schedule]["candidates"]
                for mask_name, mask in [
                    ("all", np.ones_like(phase, dtype=bool)),
                    ("matchedReturn", matched & (phase == 3)),
                ]:
                    a, b = terms(
                        base[t, s], p[t, s] - base[t, s], y[s, None, :], mask[s]
                    )
                    if name in candidates:
                        expected = candidates[name]["gains"]["group"][mask_name]["mean"]
                    else:
                        anchor = (
                            name.removesuffix("-fast")
                            if name.endswith("-fast")
                            else "internal"
                        )
                        ref = candidates[anchor]["gains"]
                        expected = (
                            ref["group"][mask_name]["mean"]
                            - ref[name][mask_name]["mean"]
                        )
                    assert abs(expected - (a - b)) < 1e-12
                    records[f"{env}/{schedule}/{mask_name}"] = [a, b]
        rows[name] = {
            "terms": records,
            "both": optimum(list(records.values())),
            "return": optimum(
                [v for k, v in records.items() if k.endswith("matchedReturn")]
            ),
        }
    assert len(rows) == 15
    return {
        "run": 2554,
        "source": seal.sha(audit.RESULT),
        "seal": audit.KEY,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report()
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
