"""R873. Restrict each forecast to a change in the trust of the remaining source."""

import json

import numpy as np
import rtm_pair_symmetric_score as study
import rtm_pair_unchecked as trust
import torch


def constrain(pred, off, on):
    return np.clip(pred, np.minimum(off, on), np.maximum(off, on))


def assess(pred, y, novel, x):
    r, off, on, matched = trust.decode(x)
    base = off + r * (on - off)
    np.testing.assert_allclose(base, pred["base"], rtol=0, atol=2e-7)
    loss = {k: (p - y) ** 2 for k, p in pred.items()}
    effects = {}
    for k in ("linear", "bilinear", *study.score.trial.MODELS):
        z = pred[k]
        constrained = constrain(z, off, on)
        new = (constrained - y) ** 2
        loss[k + "Bound"] = new
        effects[k] = {
            "changed": int((np.abs(constrained - z) > 1e-6).sum()),
            "gain": float((loss[k] - new).mean()),
            "matched": float((loss[k] - new)[matched].mean()),
            "mismatched": float((loss[k] - new)[~matched].mean()),
        }
    models = {}
    for m in study.score.trial.MODELS:
        current = loss[m + "Bound"]
        gains = {
            k: float((loss[k] - current).mean())
            for k in ("base", "linear", "bilinear", "linearBound", "bilinearBound", m + "Removed")
        }
        bounds = study.signed.pair.audit.bootstrap((loss["bilinearBound"] - current).reshape(4, 4, -1).mean(-1))
        unseen = float((loss["base"] - current)[novel].mean())
        models[m] = {
            "gains": gains,
            "bounds": bounds,
            "novel": unseen,
            "pass": min(gains.values()) >= 0.001 and effects[m]["gain"] > 0 and bounds[0] > 0 and unseen >= 0,
        }
    return {"effects": effects, "brier": {k: float(v.mean()) for k, v in loss.items()}, "models": models}


def main(run=873, assessor=assess):
    prefix = study.ROOT / "rtm-autoresearch-868"
    report = json.loads(study.Path(f"{prefix}-symmetric.json").read_bytes())
    s, key = study.signed.published()
    source, rows = study.prepare(s)
    assert report["inputDigest"] == study.signed.digest(source)
    pred = study.controls(source["sets"])
    for name, check in report["models"].items():
        path = study.Path(f"{prefix}-{name}.json.gz")
        assert study.b.decoder.sha256_file(path) == check["sha256"]
        raw = study.b.fresh.read(path)
        assert raw["inputs"] == report["inputDigest"]
        p = raw["predictions"]
        if "base" in pred:
            np.testing.assert_array_equal(p["base"], pred["base"])
        pred[name] = np.asarray(p["anchored"])
        pred["base"] = np.asarray(p["base"])
        pred[name + "Removed"] = np.asarray(p["removed"])
    y = study.labels(rows[4:], s, key)
    novel = np.array([r["novel"] for r in rows[4:]], bool).repeat(8).reshape(2, -1)
    x = np.array([r["x"] for r in rows[4:]]).reshape(2, -1, 16)
    panels = {
        tag: assessor({k: v.reshape(2, -1)[i] for k, v in pred.items()}, y[i], novel[i], x[i])
        for i, tag in enumerate(("827", "848"))
    }
    return {
        "run": run,
        "newTargets": 0,
        "heldTargets": 2048,
        "panels": panels,
        "pass": all(m["pass"] for item in panels.values() for m in item["models"].values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    study.b.decoder.print_report(main())
