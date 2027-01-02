"""R1067. Hindsight limits for trusting aligned writes at different resolutions."""

import json
from itertools import combinations

import numpy as np
import rtm_aligned_internal as study
import torch

direct, aligned, b, root = study.direct, study.aligned, study.b, study.root
MODELS = ("olmo-1b", "qwen-2b", "gemma-e2b")
ARMS = ("removed", *MODELS)
REPORT = root / "rtm-autoresearch-983-internal.json"


def solve(errors):
    """Enumerate all faces. A simplex tangent bounds the optimum even for rank loss."""
    n, m = errors.shape
    assert m == 4 and n > 0 and np.isfinite(errors).all()
    best = np.inf
    for size in range(1, m + 1):
        for group in combinations(range(m), size):
            x = errors[:, group]
            v = (
                np.linalg.lstsq(x[:, 1:] - x[:, :1], -x[:, 0], rcond=1e-12)[0]
                if size > 1
                else np.empty(0)
            )
            a = np.r_[1 - v.sum(), v]
            if min(a) < -1e-10:
                continue
            a = a.clip(0.0, 1.0)
            a /= a.sum()
            loss = float(np.mean((x @ a) ** 2))
            if loss < best:
                best = loss
                chosen = np.zeros(m)
                chosen[list(group)] = a
    r = errors @ chosen
    grad = 2 * (r @ errors) / n
    gap = float(chosen @ grad - grad.min())
    assert abs(chosen.sum() - 1) < 1e-12 and min(chosen) >= 0
    assert -1e-12 <= gap <= 1e-9
    return best, max(gap, 0.0), chosen


def resolve(errors, groups, ref):
    assert groups.shape == errors.shape[:-1]
    total, slack = 0.0, 0.0
    weights = []
    for group in np.unique(groups):
        part = errors[groups == group]
        loss, gap, w = solve(part)
        total += len(part) * loss
        slack += len(part) * gap
        weights.append({"group": int(group), "count": len(part), "weights": w.tolist()})
    value = total / groups.size
    upper = ref - value + slack / groups.size + 1e-12
    return {
        "brier": value,
        "gap": slack / groups.size,
        "weights": weights,
        "gainUpper": upper,
        "below": bool(upper < 0.0005),
    }


def evaluate(x, y, t, phase, refs):
    assert x.shape == (*y.shape, 4) and x.min() >= 0 and x.max() <= 1
    assert np.isin(y, [0, 1]).all() and np.isin(phase, range(5)).all()
    assert t.shape == (len(y),) and t.dtype == bool
    ref = min(refs.values())
    errors = x - y[..., None]
    loss = errors**2
    disagreement = x[..., 1:].var(-1)
    average = loss[..., 1:].mean(-1)
    uniform = errors[..., 1:].mean(-1) ** 2
    gap = float(abs(average - disagreement - uniform).max())
    assert gap < 1e-12
    source = np.broadcast_to(t[:, None], y.shape).astype(int)
    conditions = {
        "fixed": np.zeros_like(source),
        "source": source,
        "phase": 5 * source + phase,
        "scope": np.broadcast_to(np.arange(len(y))[:, None], y.shape),
    }
    policies = {k: resolve(errors, g, ref) for k, g in conditions.items()}
    best = float(loss.min(-1).mean())
    assert best <= min(r["brier"] for r in policies.values()) + 1e-12
    assert policies["phase"]["brier"] <= policies["source"]["brier"] + 1e-12
    assert policies["scope"]["brier"] <= policies["source"]["brier"] + 1e-12
    assert policies["source"]["brier"] <= policies["fixed"]["brier"] + 1e-12
    assert (
        policies["fixed"]["brier"] <= min(uniform.mean(), loss[..., 0].mean()) + 1e-12
    )
    policies["request"] = {
        "brier": best,
        "gainUpper": ref - best + 1e-12,
        "below": bool(ref - best + 1e-12 < 0.0005),
    }
    return {
        "reference": min(refs, key=refs.get),
        "references": refs,
        "meanModelLoss": float(average.mean()),
        "disagreement": float(disagreement.mean()),
        "uniformBrier": float(uniform.mean()),
        "uniformGain": float(ref - uniform.mean()),
        "identityError": gap,
        "policies": policies,
    }


def file(v, model):
    return root / f"rtm-autoresearch-{v}-{model}.json.gz"


def inputs():
    summary = json.loads(REPORT.read_bytes())
    assert (
        summary["run"] == 983
        and summary["inputs"] == aligned.INPUT
        and summary["controls"] == aligned.PRED
    )
    assert set(summary["models"]) == set(MODELS)
    data, controls = aligned.verify()
    _, joint, t, y, phase, _ = direct.load()
    assert y.shape == (3, 128, 64) and t.shape == (3, 128)
    np.testing.assert_array_equal(
        np.asarray([v["x"] for v in data["sets"][4:]]).reshape(joint.shape), joint
    )
    np.testing.assert_array_equal(joint[..., 1].sum(-1), controls["removed"])
    forecasts = [controls["removed"]]
    old = {}
    for model in MODELS:
        row = summary["models"][model]
        single = root / f"rtm-autoresearch-983-{model}.json"
        if single.exists():
            assert row == json.loads(single.read_bytes())
        expected = b.fresh.read(file(903, model))["report"]
        for run, name in ((983, "sha256"), (912, "reference")):
            path = file(run, model)
            assert b.decoder.sha256_file(path) == row[name]
            s, valid, preserved = study.engine.validate(
                b.fresh.read(path), model, expected, run=run
            )
            assert valid and preserved and row["valid"] and row["ordinary"]
            p = direct.forecast(joint, s)
            if run == 983:
                forecasts.append(p)
            else:
                old["adjacent_" + model] = p
    return (
        summary,
        np.stack(forecasts, -1),
        controls | old,
        t,
        y,
        phase,
        data["heldIDs"],
    )


def report():
    summary, x, other, t, y, phase, key = inputs()
    old = json.loads((root / "rtm-autoresearch-908-phases.json").read_bytes())
    panels = {}
    for i, label in enumerate(direct.phases.IDS):
        k = str(label)
        refs = {m: float(((z[i] - y[i]) ** 2).mean()) for m, z in other.items()}
        refs["best908"] = min(old["panels"][k]["brier"].values())
        for j, m in enumerate(MODELS, 1):
            row = summary["models"][m]["panels"][k]
            assert (
                abs(float(((x[i, ..., j] - y[i]) ** 2).mean()) - row["brier"]) < 1e-12
            )
            for method, gain in row["margins"].items():
                control = "adjacent_" + m if method == "adjacentInternal" else method
                assert abs(refs[control] - row["brier"] - gain) < 1e-12
        panels[k] = evaluate(x[i], y[i], t[i], phase[i], refs)
    return {
        "run": 1067,
        "source": b.decoder.sha256_file(REPORT),
        "heldIDs": key,
        "heldTargets": int(y.size),
        "newTargets": 0,
        "arms": list(ARMS),
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
