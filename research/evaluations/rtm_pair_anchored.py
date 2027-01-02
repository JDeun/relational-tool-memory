"""R842–843. Evaluate a correction about the direct posterior with a paired frozen read."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_bilinear as control
import torch

ROOT, b, score, audit = control.ROOT, control.b, control.score, control.audit


def origins(data):
    # After the single receipt, only one value of the inspected provenance bit has mass.
    x = np.array([v["x"] for v in data])
    positive = 2 * x[..., [10, 11, 14, 15]].sum(-1)
    match = positive > 0.5
    np.testing.assert_allclose(positive, match.astype(float), atol=1e-12, rtol=0)
    assert (match == match[..., :1]).all() and match.any() and not match.all()
    return match.reshape(-1)


def evaluate(data, ref, path, run, bilinear):
    name = ref["model"]
    baseline = ROOT / f"rtm-autoresearch-840-{name}.json.gz"
    assert b.decoder.sha256_file(baseline) == ref["sha256"]
    old, r = b.fresh.read(baseline), b.fresh.read(path)
    for k in ("model", "layer", "inputs", "public", "bridge", "seed"):
        assert old[k] == r[k]
    assert r["inputs"] == score.study.digest(data)
    assert r["run"] == (843 if run == 843 else 840)
    assert r["matrices"]["direct"] == old["matrices"]["direct"]
    assert all(len(t) == 64 and np.isfinite(t).all() for t in r["trainingLoss"].values())
    assert np.asarray(r["matrices"]["internal"]).shape == (8, 8) and np.isfinite(r["matrices"]["internal"]).all()
    p = {k: np.array(v) for k, v in r["predictions"].items()}
    assert all(v.shape == (1024,) and np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in p.values())
    for k in ("prior", "base", "direct", "off", "frozen", "withdrawn"):
        np.testing.assert_allclose(p[k], old["predictions"][k], atol=1e-6, rtol=0)
    pred = np.clip(p["base"] + (p["internal"] - p["frozen"]), 0, 1)
    checks = {}
    if run == 843:
        np.testing.assert_allclose(pred, p["anchored"], atol=1e-7, rtol=0)
        pred = p["anchored"]
        checks = {
            a: float(np.abs(p[a] - p[c]).max())
            for a, c in [("initial", "base"), ("retracted", "prior"), ("restored", "anchored")]
        }
        checks.update({"logitWithdraw": r["withdraw"], "logitRestore": r["restore"]})
    clean = sum(v["cases"] for v in r["ordinary"].values()) == 612 and all(
        v["maxLogitDelta"] == 0 for v in r["ordinary"].values()
    )
    p.update(bilinear=bilinear, anchored=pred)
    y = np.array([v["y"] for v in data[4:]]).reshape(-1)
    loss = {k: (v - y) ** 2 for k, v in p.items()}
    gain = {k: loss[k] - loss["anchored"] for k in ("base", "direct", "bilinear", "internal")}
    bounds = audit.bootstrap(gain["bilinear"].reshape(4, 4, -1).mean(-1))
    novel = np.array([v["novel"] for v in data[4:]], bool).reshape(-1).repeat(8)
    match = origins(data[4:])
    breakdown = {}
    for key, mask in (("matched", match), ("mismatched", ~match), ("novel", novel)):
        breakdown[key] = {
            "n": int(mask.sum()),
            "vsBase": float(gain["base"][mask].mean()),
            "checkOnly": float((loss["prior"] - loss["base"])[mask].mean()),
        }
    success = (
        min(gain[k].mean() for k in ("base", "direct", "bilinear")) >= 0.001
        and bounds[0] > 0
        and breakdown["novel"]["vsBase"] >= 0
    )
    return {
        "model": name,
        "sha256": b.decoder.sha256_file(path),
        "costs": r["costs"] if run == 843 else None,
        "brier": {k: float(v.mean()) for k, v in loss.items()},
        "bounds": bounds,
        "breakdown": breakdown,
        "ordinaryPreserved": clean,
        "maxDiff": checks,
        "pass": bool(success and clean and max(checks.values(), default=0) <= 1e-6),
    }


def report(proofs):
    run = 843 if proofs else 842
    ref = json.loads((ROOT / "rtm-autoresearch-840-training.json").read_bytes())
    data = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"]
    bilinear, matrix, _ = control.fit(data)
    compare = json.loads((ROOT / "rtm-autoresearch-841-bilinear.json").read_bytes())
    np.testing.assert_allclose(matrix, compare["matrix"], atol=1e-6, rtol=0)
    if not proofs:
        proofs = [ROOT / f"rtm-autoresearch-840-{r['model']}.json.gz" for r in ref["results"]]
    results = [evaluate(data, r, p, run, bilinear) for r, p in zip(ref["results"], proofs, strict=True)]
    assert all(abs(r["brier"]["bilinear"] - compare["brier"]) < 1e-9 for r in results)
    return {
        "run": run,
        "newTargets": 0,
        "heldTargets": 1024,
        "results": results,
        "advance": all(r["pass"] for r in results),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--proofs", type=Path, nargs=2)
    torch.set_num_threads(1)
    b.decoder.print_report(report(parser.parse_args().proofs))
