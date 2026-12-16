"""R903/906. Verify the reversible discount, measure interventions and compare with direct controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_gap as gap
import rtm_pair_gap_train as fit
import rtm_pair_horizon_score as base
import torch

trial, b, ROOT = gap.trial, gap.b, gap.ROOT
MODELS = trial.inputs.MODELS
PANELS = base.wait.error.names


def controls(source):
    rows = source["sets"]
    memory, change = fit.train.tensors(rows[4:], "cpu")
    values, audit = {}, {}
    for key, func in (("linear", base.linear), ("bilinear", base.bilinear)):
        w, history = fit.fit(func, rows, "cpu")
        assert w.isfinite().all() and w.norm() > 0 and len(history) == 64
        assert not func(memory, change, torch.zeros_like(w)).any()
        assert not func(memory, torch.zeros_like(change), w).any()
        g = fit.project(func(memory, change, w)).numpy().reshape(3, 128, 8)
        assert not g[:, :, 0].any()
        values[key] = g
        audit[key] = {"matrix": w.tolist(), "loss": history}
    return values, audit


def model(path, key, name, version=903):
    proof = b.fresh.read(path)
    assert (proof["run"], proof["inputs"], proof["model"]) == (version, key, name)
    w = np.asarray(proof["matrix"])
    assert w.shape == (8, 8) and np.isfinite(w).all()
    assert len(proof["trainingLoss"]) == 64 and np.isfinite(proof["trainingLoss"]).all()
    predictions = {
        k: np.asarray(v).reshape(3, 128, 8) for k, v in proof["predictions"].items()
    }
    assert all(
        np.isfinite(x).all() and np.abs(x).max() <= 1 for x in predictions.values()
    )
    delta = predictions["residual"]
    # The subtraction was performed in the model's tensor dtype. Verify it from the stored endpoints.
    expected = predictions["learned"] - predictions["frozen"]
    np.testing.assert_allclose(delta, expected, atol=6e-8, rtol=0)
    ordinary = list(proof["ordinary"].values())
    retained = sum(p["cases"] for p in ordinary) == 612 and all(
        p["maxLogitDelta"] == 0 for p in ordinary
    )
    checks = {k: proof[k] for k in ("remove", "same", "restore", "withdraw")}
    checks.update(
        {
            k: float(np.abs(predictions[k]).max())
            for k in ("removed", "currentOnly", "retracted")
        }
    )
    checks["restored"] = float(np.abs(predictions["restored"] - delta).max())
    g = np.clip(delta, 0, 1)
    checks["first"] = float(g[:, :, 0].max())
    return {
        k: predictions[k].clip(0, 1)
        for k in ("residual", "removed", "currentOnly", "restored", "retracted")
    }, {
        "sha256": b.decoder.sha256_file(path),
        "matrixNorm": float(np.linalg.norm(w)),
        "ordinary": retained,
        "checks": checks,
        "trainSeconds": proof["trainSeconds"],
        "readSeconds": proof["readSeconds"],
        "peakBytes": proof["peakBytes"],
        "pass": bool(
            retained
            and max(checks.values()) <= 1e-6
            and checks["first"] == 0
            and np.linalg.norm(w) > 0
        ),
    }


def apply_gate(verified, excluded, t, raw):
    assert t.dtype == bool and t.shape == (128,)
    assert raw.shape == verified.shape == excluded.shape == (128, 8)
    assert np.isfinite(raw).all() and raw.min() >= 0 and raw.max() <= 1
    g = np.where(t[:, None], raw, 0.0)
    pred = verified + g * (excluded - verified)
    np.testing.assert_array_equal(pred[~t], excluded[~t])
    return pred, g


def stats(g, t):
    active = g > 0
    return {
        "eligible": int(8 * t.sum()),
        "nonzero": int(active.sum()),
        "fractionEligible": float(active[t].mean()),
        "total": float(g.sum()),
        "max": float(g.max()),
        "backToZero": int((active[:, :-1] & ~active[:, 1:]).sum()),
        "stayedZero": int((~active[t].any(-1)).sum()),
    }


def assess(x, t, y, novel, gates, audits, reference):
    _, off, on, _ = trial.choice.decode(x)
    verified = np.where(t[:, None], on, off)
    assert t.sum() == 64 and y.shape == (128, 8)
    forecasts = {"verified": verified, "drop": off}
    activity = {}
    for k, raw in gates.items():
        forecast, used = apply_gate(verified, off, t, raw)
        forecasts[k] = forecast
        activity[k] = stats(used, t)
    losses = {k: (p - y) ** 2 for k, p in forecasts.items()}
    scores = {k: float(v.mean()) for k, v in losses.items()}
    for k, v in (("verified", "brierVerified"), ("drop", "brierDrop")):
        np.testing.assert_allclose(scores[k], reference[v], atol=1e-12, rtol=0)
    checks = {}
    for m, audit in audits.items():
        refs = ("verified", "drop", "linear", "bilinear", m + "Removed", m + "Current")
        margins = {k: scores[k] - scores[m] for k in refs}
        diff = losses[m + "Removed"] - losses[m]
        comparison = base.wait.primary.compare(diff, novel)
        restored = float(np.abs(forecasts[m + "Restored"] - forecasts[m]).max())
        retracted = float(np.abs(forecasts[m + "Retracted"] - verified).max())
        invariant = (x[..., :8] == x[..., 8:]).all(-1)
        unchanged = float(gates[m][invariant].max())
        checks[m] = {
            "gain": margins,
            "vsRemoved": comparison,
            "restoredMax": restored,
            "retractedMax": retracted,
            "unchangedMax": unchanged,
            "unmatchedMax": float(np.abs(forecasts[m][~t] - off[~t]).max()),
            "pass": bool(
                audit["pass"]
                and min(margins.values()) >= 0.001
                and comparison["bounds"][0] > 0
                and comparison["novel"] >= 0
                and max(restored, retracted) <= 1e-6
                and unchanged == 0
            ),
        }
    return {"brier": scores, "discount": activity, "tests": checks}


def load(folder, version=903):
    assert version in (903, 906)
    if version == 906:
        import rtm_pair_gap_neutral as neutral

        source, transform = neutral.prepare(), neutral.notice.neutral
    else:
        source, transform = gap.prepare(), gap.adjacent
    assert source == b.fresh.read(ROOT / f"rtm-autoresearch-{version}-inputs.json.gz")
    key = trial.digest(source)
    gates, direct = controls(source)
    audits = {}
    if folder:
        for name in MODELS:
            p, audits[name] = model(
                folder / f"r{version}-{name}.json.gz", key, name, version
            )
            for field, tag in (
                ("residual", ""),
                ("currentOnly", "Current"),
                ("removed", "Removed"),
                ("restored", "Restored"),
                ("retracted", "Retracted"),
            ):
                gates[name + tag] = p[field]
    x, t, y, novel, _ = base.wait.history()
    new = transform(x)
    np.testing.assert_array_equal(
        new, np.array([r["x"] for r in source["sets"][4:]]).reshape(new.shape)
    )
    return new, t, y, novel, gates, {"inputs": key, "direct": direct, "models": audits}


def run(folder, version=903):
    x, t, y, novel, gates, audit = load(folder, version)
    previous = json.loads((ROOT / "rtm-autoresearch-901-gap.json").read_bytes())
    panels = {}
    for i, key in enumerate(PANELS):
        panels[key] = assess(
            x[i],
            t[i],
            y[i],
            novel[i],
            {k: v[i] for k, v in gates.items()},
            audit["models"],
            previous["panels"][key],
        )
    if version == 906 and audit["models"]:
        first = json.loads((ROOT / "rtm-autoresearch-903-gap.json").read_bytes())
        assert set(first["models"]) == set(MODELS)
        for label, row in panels.items():
            initial = first["panels"][label]["brier"]
            for k in ("drop", "verified"):
                np.testing.assert_allclose(
                    row["brier"][k], initial[k], atol=1e-12, rtol=0
                )
            for m, test in row["tests"].items():
                for k in ("linear", "bilinear", m):
                    test["gain"]["903-" + k] = initial[k] - row["brier"][m]
                test["pass"] = test["pass"] and min(test["gain"].values()) >= 0.001
    return {
        "run": version,
        **audit,
        "heldTargets": 3072,
        "newTargets": 0,
        "simulatedNotices": True,
        "panels": panels,
        "pass": bool(audit["models"])
        and all(row["tests"][m]["pass"] for row in panels.values() for m in MODELS),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--trial", type=int, choices=(903, 906), default=903)
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(run(args.folder, args.trial))
