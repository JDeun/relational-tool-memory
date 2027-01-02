"""R2263–2265. Compare locked confirmation alarms at one lookup per path."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_deadline as trial
import torch

ARCHIVES = {
    "2162-anchor-forecast": (
        "191e13f8a9c872f3a6859cf48cc88ce925152c2db6ab7a36458a2ee0ed7a19de",
        ("internal", "direct", "mlp", "constant", "relationOff"),
    ),
    "2184-tables": (
        "97fd86f6272c7ea9975130e14e8b96c47ece25b2c881bbfca367ea89a46fb7a5",
        ("constant", "ordinal", "risk", "joint"),
    ),
    "2180-thresholds": (
        "ecbab070cbac92005986de5ec8b70e8a0b2381bda62031b541147e835d3c1247",
        ("trained", "low", "high"),
    ),
}
W = trial.prior.scalar.WEIGHT
PHASES = ("all", "returnedRule")
PROTECTED = ("change", "fault", "returnedRule")


def restore(base, q, first):
    h, p = np.indices(first.shape)
    return np.where(first[..., None] < 0, base, q[first + 1, h, p])


def policies(replay):
    base, q = replay[:2]
    steps, flips, threshold = trial.verify(*replay)
    alarms = {}
    for name, (sha, names) in ARCHIVES.items():
        path = trial.data.PATH.with_name("rtm-autoresearch-" + name + ".npz")
        assert trial.data.model.sha(path) == sha
        with np.load(path) as f:
            if "names" in f:
                assert names == tuple(f["names"])
            np.testing.assert_array_equal(f["steps"], steps)
            np.testing.assert_array_equal(f["flips"], flips)
            for arm, first, old in zip(names, f["choices"], f["forecast"], strict=True):
                assert first.min() >= -1 and first.max() < 8
                np.testing.assert_allclose(
                    restore(base, q, first), old, rtol=0, atol=1e-12
                )
                key = "table_" + arm if name == "2184-tables" else arm
                assert key not in alarms
                alarms[key] = first
    np.testing.assert_array_equal(alarms["relationOff"], threshold)
    alarms["slot4"] = np.full_like(threshold, 3)
    return steps, flips, alarms


def select_all(q, steps, flips, alarms):
    audit = {}
    choices = {}
    forecasts = {}
    for k, first in alarms.items():
        p, t, j = trial.select(q, steps, first, 4)
        assert (t >= 0).all() and (t < 64).all() and ((j >= 0) & (j < 4)).all()
        visible = np.where(np.arange(64) >= t[..., None], j[..., None] + 1, 0)
        count, err = trial.prefix.audit(np.stack([visible, p], axis=-1), steps, flips)
        assert count > 0 and err < 1e-10
        audit[k] = {
            "pairs": count,
            "error": err,
            "frequencies": [float(((j == i) @ W).mean()) for i in range(4)],
        }
        forecasts[k] = p
        choices[k] = j
    return forecasts, choices, audit


def gates(rows, protect):
    return {
        "different": rows["relationOff"]["changed"] >= 0.01,
        "superior": min(
            v[phase]["bounds"][0] for v in rows.values() for phase in PHASES
        )
        > 0,
        "protected": min(min(protect[k]["panelMeans"]) for k in PROTECTED) >= 0,
    }


def report(replay):
    steps, flips, alarms = policies(replay)
    pred, choices, audit = select_all(replay[1], steps, flips, alarms)
    pred["none"] = replay[0]
    assert next(iter(pred)) == "internal"
    raw, masks = trial.review.previous.risks(np.stack(list(pred.values())))
    draws = trial.review.paired.draws()
    rows = {}
    for i, k in enumerate(choices):
        if i:
            row = {
                phase: trial.compare(raw[i] - raw[0], masks[phase], draws)
                for phase in PHASES
            }
            row["changed"] = float(((choices[k] != choices["internal"]) @ W).mean())
            rows[k] = row
    protect = {k: trial.compare(raw[-1] - raw[0], masks[k], draws) for k in PROTECTED}
    checks = gates(rows, protect)
    return {
        "run": 2265,
        "archives": ARCHIVES,
        "source": trial.LOCK,
        "draws": len(draws),
        "audit": audit,
        "brier": {
            n: {k: float(raw[i][masks[k]].mean()) for k in PHASES}
            for i, n in enumerate(pred)
        },
        "gains": rows,
        "protected": protect,
        "checks": checks,
        "advance": all(checks.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
