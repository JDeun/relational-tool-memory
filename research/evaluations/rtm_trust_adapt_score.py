"""R1207. Score precommitted inspection choices on paired development paths."""

import json

import numpy as np
import rtm_trust_adapt as plan
import rtm_trust_balance_score as study
import torch

b, root = plan.b, plan.root
LOCK = "d75e670ed93b0a4da04835ddc39e160511c4b45903acc39c4ef01e10cf4ede2a"


def analyze(row, phase, y, cut):
    z = np.array([r["joint"] for r in row])
    assert z.shape == (128, 64, 4, 2) and z.min() >= 0
    np.testing.assert_allclose(z.sum((2, 3)), 1, atol=1e-12, rtol=0)
    c, f = z[:, :, 1:3].sum(-1).transpose(2, 0, 1)
    a = c + f
    r = np.divide(c, a, out=np.full_like(c, 0.5), where=a > 0)
    active = np.isin(phase, [1, 2])
    gold = phase == 1
    seen = np.arange(64) >= np.repeat(cut, 2)[:, None]
    hidden = active & ~seen
    assert (a[active] > 0).all()
    np.testing.assert_array_equal(hidden[::2], hidden[1::2])
    assert np.all(gold[::2][hidden[::2]] != gold[1::2][hidden[::2]])
    floor = 0.25 * hidden.sum() / active.sum()
    cause = (r - gold) ** 2
    excess = ((r[hidden] - 0.5) ** 2).sum() / active.sum()
    visible = cause[active & seen].sum() / active.sum()
    assert abs(floor + excess + visible - cause[active].mean()) < 1e-12
    losses = (z[:, :, :, 1].sum(-1) - y) ** 2
    checks = len(row[0]["steps"])
    assert all(len(rec["steps"]) == len(set(rec["steps"])) == checks for rec in row)
    return losses, {
        "checks": checks,
        "coverage": float(1 - 4 * floor),
        "visible": int((active & seen).sum()),
        "hidden": int(hidden.sum()),
        "floor": float(floor),
        "excess": float(excess),
        "revealedLoss": float(visible),
        "cause": float(cause[active].mean()),
        "tool": float(losses.mean()),
        "phases": [float(losses[phase == i].mean()) for i in range(5)],
    }


def report():
    raw = b.fresh.read(plan.PATH)
    assert (
        plan.digest(raw) == LOCK
        and raw["prices"] == plan.PRICES
        and raw["extra"] == plan.EXTRA
    )
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    assert np.isin(phase, [1, 2]).sum() == 1774
    losses, rows = {}, {}
    for k in plan.policy.POLICIES:
        trace = [r[k] for r in raw["paths"]]
        cut = [plan.verify(a, c) for a, c in zip(trace[::2], trace[1::2], strict=True)]
        assert cut == raw["firstDifference"][k]
        losses[k], rows[k] = analyze(trace, phase, y, cut)
        assert rows[k]["checks"] == (32 if k == "all" else 8)
    ref = json.loads((root / "rtm-autoresearch-1204-supervised.json").read_bytes())[
        "pairs"
    ]
    original = rows["original"]
    assert original["hidden"] == 850 and abs(ref["cause"] - original["cause"]) < 1e-12
    assert abs(ref["base"] - original["tool"]) < 1e-12
    assert np.all(
        np.asarray(raw["firstDifference"]["all"])[None]
        <= np.array(list(raw["firstDifference"].values()))
    )
    comparisons = {}
    for k in rows:
        for j in ("original", "uncertain"):
            gain = losses[k] - losses[j]
            comparisons[f"{j}_vs_{k}"] = study.compare(gain, True) | {
                "phases": [float(gain[phase == i].mean()) for i in range(5)],
                "causeGain": rows[k]["cause"] - rows[j]["cause"],
                "coverageGain": rows[j]["coverage"] - rows[k]["coverage"],
            }
    passed = rows["uncertain"]["coverage"] >= original["coverage"] + 0.05 and all(
        comparisons["uncertain_vs_" + k]["pass"]
        and rows["uncertain"]["cause"] < rows[k]["cause"]
        for k in rows
        if k not in ("all", "uncertain")
    )
    return {
        "run": 1207,
        "forecasts": LOCK,
        "newTargets": 0,
        "heldTargets": 8192,
        "pairs": 64,
        "arms": rows,
        "comparisons": comparisons,
        "pass": passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
