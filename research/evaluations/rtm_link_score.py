"""R1166–68. Score registered swap policies by complete episode order."""

import numpy as np
import rtm_link_direct as study
import torch

LOCK = "e2f6d1e2acc2f1bff70b9223834cafc8395836a34b29aa35e15cbb5b6a80703a"
test = study.test


def hit(blocks, method):
    values = []
    for v in blocks:
        p = np.asarray(v[method])
        assert p.shape == (120, 16) and p.min() >= 0
        np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=1e-12)
        values.append((p * study.swap.MASK).sum(1).mean())
    ordered = np.asarray(values).reshape(32, 2, 2).mean(2)
    return ordered[np.arange(32)[:, None], (np.arange(32)[:, None] % 2) ^ np.arange(2)]


def comparisons(old, rows, name, prior):
    outcomes = {k: hit(v["blocks"], "table") for k, v in old.items()}
    own = {k: hit(v["blocks"], "own") for k, v in rows.items()}
    frozen = {k: hit(v["blocks"], "frozen") for k, v in rows.items()}
    assert set(own) & set(outcomes) == {"off"}
    np.testing.assert_array_equal(outcomes["off"], own["off"])
    np.testing.assert_array_equal(own["off"], frozen["off"])
    all_scores = outcomes | own
    controls = set(outcomes) | set(prior)
    assert name not in controls
    result = {}
    for axis, panel in enumerate(("pairs", "mixed")):
        selected = own[name][:, axis]
        values = {k: float(v[:, axis].mean()) for k, v in all_scores.items()}
        best = max(sorted(controls), key=values.get)
        gains = selected - outcomes["off"][:, axis]
        delta = values[name] - values[best]
        wins = int((gains > 1e-12).sum())
        result[panel] = {
            "mean": values,
            "frozen": {k: float(v[:, axis].mean()) for k, v in frozen.items()},
            "winsOff": wins,
            "best": best,
            "delta": delta,
            "pass": delta >= 0.02 and wins >= 24,
            "byOrder": {k: v[:, axis].tolist() for k, v in all_scores.items()},
        }
    return {
        "primary": name,
        "controls": sorted(controls),
        "pass": all(t["pass"] for t in result.values()),
        **result,
    }


def controls():
    doc = test.b.fresh.read(study.PATH)
    assert test.digest(doc) == LOCK and doc == study.prepare()
    old = study.data.previous.read(None, study.data.previous.DIRECT)
    return old, doc["rows"]


def report():
    old, rows = controls()
    metrics = {}
    for k, v in rows.items():
        b = np.array(v["bits"])
        fit = v["fit"]
        extra = {}
        if "chosen" in fit:
            assert abs(fit["loss"][fit["chosen"]] - v["hardLoss"]) < 1e-12
            extra = {n: y for n, y in fit.items() if n != "loss"}
        if "training" in fit:
            extra = {"initial": fit["training"][0], "final": fit["training"][-1]}
        metrics[k] = {
            "loss": v["hardLoss"],
            "flipped": int((b != rows["off"]["bits"]).sum()),
            "ones": int(b.sum()),
            **extra,
        }
    return {
        "run": 1167,
        "inputs": study.fit.DIGEST,
        "forecasts": LOCK,
        "trials": 15360,
        "newTargets": 0,
        "train": metrics,
        **comparisons(old, rows, "bilinear", ["threshold", "codebook"]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    test.b.decoder.print_report(report())
