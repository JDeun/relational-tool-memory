"""R1463. Compare joint updates to every frozen R1459 arm on R1381 development data."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_trust_coupled_fit as model
import rtm_trust_symmetry_score as previous
import torch

trial, b, digest = previous.trial, model.b, model.digest
PRIMARY = model.PRIMARY
REF = trial.root / "rtm-autoresearch-1459-symmetry.json"


def verify(doc):
    assert doc["run"] == 1462 and doc["primary"] == PRIMARY
    assert (
        doc["inputs"] == model.LOCK
        and doc["train"] == model.fit.LOCK
        and doc["flags"] == model.model.FLAGS
    )
    assert doc["revision"] == model.fit.qwen.checkpoint.REVISION
    assert doc["ordinary"] == 0 and doc["shape"] == [6, 248320]
    assert (
        set(doc["checks"]) == {"swap", "off", "empty", "withdraw", "restore"}
        and max(doc["checks"].values()) <= 1e-6
    )
    with redirect_stdout(sys.stderr):
        _, (x, w, p), err = model.inputs()
    assert abs(err - doc["featureError"]) <= 1e-7
    signals = torch.tensor(doc["signals"], dtype=torch.float64)
    assert signals.shape == (model.N, 2) and signals.isfinite().all()
    assert set(doc["learned"]) == set(model.READ)
    pred = doc["predictions"]
    assert set(pred) == set(model.READ | model.ABLATE)
    for k, arm in doc["learned"].items():
        matrix = torch.tensor(arm["matrix"])
        assert matrix.shape == (8, 8) and matrix.isfinite().all() and matrix.norm() > 0
        trace = np.array(arm["trace"])
        assert trace.shape == (256, 3) and np.isfinite(trace).all()
        if k != "pair_mean":
            loss = 0.001 * (
                np.logaddexp(trace[:, 1] * 1000, trace[:, 2] * 1000) - np.log(2)
            )
            np.testing.assert_allclose(loss, trace[:, 0], rtol=1e-6, atol=1e-7)
        if model.READ[k] in model.fit.KINDS:
            s = torch.stack(model.fit.direct(model.READ[k], x, matrix).chunk(2), 1)
            np.testing.assert_allclose(
                model.predict(w, p, s).numpy(), pred[k], rtol=0, atol=1e-6
            )
    for k in (PRIMARY, "pair_same_average"):
        y = model.predict(w, p, signals, k != PRIMARY)
        np.testing.assert_allclose(y.numpy(), pred[k], rtol=0, atol=1e-12)
    assert len(doc["hooks"]) == 2
    for side, h in enumerate(doc["hooks"]):
        assert (
            h["sites"] == model.parent.prev.sites(x.chunk(2)[side])
            and h["error"] <= 1e-5
        )
        np.testing.assert_allclose(
            np.asarray(pred[PRIMARY])[h["sites"]], h["full"], rtol=0, atol=1e-5
        )
    return previous.pack(pred), (w * p).sum(1).numpy().reshape(16, 16, 64)


def evaluate(arms, y, phase, flags, counts):
    assert len(arms) == 146 and all(
        a.shape == y.shape and a.min() >= 0 and a.max() <= 1 for a in arms.values()
    )
    loss = {k: (p - y) ** 2 for k, p in arms.items()}
    main = loss[PRIMARY]
    known = np.where(flags[..., None], loss["force"], loss["ignore"])
    excess = {
        k: float((main - known)[m].mean())
        for k, m in (("matched", flags), ("wrong", ~flags))
    }
    masks = {
        "matched": flags,
        "wrong": ~flags,
        "ruleReturn": phase == 3,
        "channelReturn": phase == 4,
    }
    by_group = {
        k: {g: float((v - main)[m].mean()) for g, m in masks.items()}
        for k, v in loss.items()
        if k != PRIMARY
    }
    guard = max(excess.values()) <= 0.0005 and all(
        min(by_group[k].values()) >= 0 for k in ("posterior", "prior_compat")
    )
    vs = {
        k: trial.grade.compare(v - main, counts)
        for k, v in loss.items()
        if k != PRIMARY
    }
    passed = guard and all(
        v["gain"] >= 0.0005 and v["bounds"][0] > 0 and min(v["families"]) > 0
        for v in vs.values()
    )
    return {
        "brier": {k: float(v.mean()) for k, v in loss.items()},
        "vs": vs,
        "groups": by_group,
        "pass": passed,
        "guard": guard,
        "knownExcess": excess,
        "attribution": previous.earlier.earlier.attribution(arms, y, phase, flags),
    }


def report(head):
    trial.verify.publication(
        [
            REF,
            model.PATH,
            model.four.PATH,
            model.parent.PATH,
            model.fit.data.PATH,
            model.model.teacher.INPUT,
            Path(__file__),
            *[
                Path(m.__file__)
                for m in (
                    model,
                    model.four,
                    model.model,
                    model.query,
                    model.query.write,
                    model.parent,
                    previous,
                    previous.earlier,
                    trial,
                )
            ],
        ],
        head,
    )
    doc = b.fresh.read(model.PATH)
    current, unmodified = verify(doc)
    ref = json.loads(REF.read_bytes())
    old = b.fresh.read(model.parent.PATH)
    assert digest(old) == ref["predictions"]
    a, c = previous.verify(old)
    prior = previous.earlier
    raw = b.fresh.read(prior.replay.PATH)
    assert digest(raw) == json.loads(previous.REF.read_bytes())["predictions"]
    rows = prior.verify(raw)
    original, base, y, phase, flags = prior.load()
    np.testing.assert_allclose(unmodified, base["prior_compat"], atol=1e-9, rtol=0)
    arms = base | rows | previous.combine(a, c) | current
    panels = {}
    counts = trial.grade.draws()
    for label, start in (("usual", 0), ("shifted", 8)):
        sl = slice(start, start + 8)
        assert (
            trial.grade.grade(
                y[sl], flags[sl], phase[sl], {k: v[sl] for k, v in base.items()}, counts
            )
            == original["panels"][label]
        )
        row = evaluate(
            {k: v[sl] for k, v in arms.items()}, y[sl], phase[sl], flags[sl], counts
        )
        assert all(
            row["brier"][k] == v for k, v in ref["panels"][label]["brier"].items()
        )
        panels[label] = row
    return {
        "run": 1463,
        "primary": PRIMARY,
        "publication": head,
        "predictions": digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("publication")
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(report(args.publication))
