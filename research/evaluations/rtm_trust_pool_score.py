"""Replay all published controls and grade on previously published R1381 outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_pool_grade as grade
import torch

model = grade.model
pool, fit, trial = model.pool, model.fit, model.trial
b, digest = model.b, model.digest


def verify(doc):
    assert (
        doc["valid"]
        and doc["inputs"] == model.LOCK
        and doc["revision"] == fit.qwen.checkpoint.REVISION
    )
    assert (
        doc["shape"] == [6, 248320]
        and doc["ordinary"] == 0
        and max(doc["checks"].values()) <= 1e-6
    )
    assert doc["primary"] == model.MAIN
    source = json.loads(pool.PATH.read_bytes())
    assert source == pool.prepare()
    direct = b.fresh.read(trial.panel.DIRECT)
    x, s, _, _, refs, _ = model.features(direct, source)
    preds = {k: np.asarray(v) for k, v in doc["predictions"].items()}
    assert len(preds) == 10
    for k, r in refs.items():
        np.testing.assert_array_equal(r, preds[k])
    for k in ("pooled", model.MAIN):
        np.testing.assert_array_equal(preds[k + "_opposite"], model.reverse(preds[k]))
    w = model.model.matrices(model.model.frozen())
    for k, j in (("pooled_bilinear", "bilinear"), ("pooled_quadratic", "interaction")):
        p = fit.infer(x, s, lambda z, m: fit.direct("bilinear", z, m), w[j])[0]
        np.testing.assert_allclose(
            preds[k], p.numpy().reshape(model.SHAPE), rtol=0, atol=1e-6
        )
    seen = []
    for block in doc["hooks"]:
        seen.extend(block["ids"])
        np.testing.assert_allclose(
            preds[model.MAIN].ravel()[block["ids"]], block["full"], rtol=0, atol=1e-5
        )
    first = (np.arange(16) * 14 + np.arange(16) % 14) * 1024
    np.testing.assert_array_equal(
        seen, [i + int(x[i : i + 1024, 5].argmax()) for i in first]
    )
    return preds


def targets():
    ref = json.loads((pool.root / "rtm-autoresearch-1381-trial.json").read_bytes())
    items, forecasts, prior, key = trial.load()
    assert (
        key == pool.sensitivity.KEY == ref["commitment"]
        and ref["publication"] == pool.sensitivity.HEAD
    )
    rows, labels = [], []
    for item, p in zip(items, forecasts, strict=True):
        v = item["version"]
        path = trial.target(v)
        assert trial.sha(path) == ref["targets"][str(v)]
        arc = b.fresh.read(path)
        assert arc["publication"] == pool.sensitivity.HEAD
        rows.append(trial.decode(item, p, arc, key))
        with trial.fresh.active(v):
            labels.append(list(trial.panel.assigned(v, item["data"], verify=True)))
    y, phase = map(np.stack, zip(*rows, strict=True))
    return (
        y,
        phase,
        np.asarray(labels, bool),
        {k: np.broadcast_to(v[:, None], model.SHAPE) for k, v in prior.items()},
        ref,
    )


def report(head):
    trial.verify.publication(
        [
            pool.PATH,
            model.PATH,
            Path(pool.__file__),
            Path(model.__file__),
            Path(grade.__file__),
            Path(__file__),
        ],
        head,
    )
    doc = b.fresh.read(model.PATH)
    preds = verify(doc)
    y, phase, m, old, ref = targets()
    panels = {}
    for label, i in (("usual", 0), ("shifted", 8)):
        sl = slice(i, i + 8)
        arms = {k: p[sl] for k, p in (old | preds).items()}
        data = grade.grade(y[sl], m[sl], phase[sl], arms)
        assert all(
            abs(data["brier"][k] - v) < 1e-12
            for k, v in ref["panels"][label]["brier"].items()
            if k != "known"
        )
        panels[label] = data
    return {
        "run": 1409,
        "publication": head,
        "predictions": digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
        "estimatePass": all(p["estimatePass"] for p in panels.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("publication")
    torch.set_num_threads(4)
    b.decoder.print_report(report(parser.parse_args().publication))
