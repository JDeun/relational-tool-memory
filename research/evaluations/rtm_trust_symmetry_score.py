"""R1459. Compare two-order memory reads to symmetric four-state inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_group_replay_score as earlier
import rtm_trust_symmetry_fit as train
import torch

model, fit, trial, b, digest = (
    train.model,
    train.fit,
    train.trial,
    train.b,
    train.digest,
)
PRIMARY = "average_" + model.PRIMARY
REF = trial.root / "rtm-autoresearch-1456-replay.json"


def pack(rows):
    return {k: np.asarray(v).reshape(16, 16, 64) for k, v in rows.items()}


def direct(entries):
    return {
        k: np.stack([r["predictions"][k] for r in entries])
        for k in entries[0]["predictions"]
    }


def verify(doc):
    assert doc["run"] == 1458 and doc["primary"] == PRIMARY
    assert doc["parents"] == [train.prev.INPUT, train.LOCK, train.prev.MAIN]
    assert doc["ordinary"] == 0 and doc["shape"] == [6, 248320]
    main, _ = train.prev.weights()
    both = []
    for entries, row in zip(train.inputs(), doc["rows"], strict=True):
        x, o = train.features(entries)
        p = pack(row["predictions"])
        assert set(p) == set(model.READ | model.ABLATE)
        assert (
            set(row["checks"]) == {"off", "withdraw", "empty", "restore"}
            and max(row["checks"].values()) <= 1e-6
        )
        h = row["hook"]
        assert (
            h["ids"] == train.prev.sites(x) and h["zero"] <= 1e-8 and h["error"] <= 1e-5
        )
        np.testing.assert_allclose(
            p[model.PRIMARY].ravel()[h["ids"]], h["pred"], rtol=0, atol=1e-5
        )
        for key in fit.KINDS:
            k = "group_" + key
            w = torch.tensor(main["learned"][k]["matrix"])
            expected = fit.predict(x, o, fit.direct(key, x, w))
            np.testing.assert_allclose(
                p[k].ravel(), expected.numpy(), atol=1e-6, rtol=0
            )
        both.append(p | direct(entries))
    return both


def combine(a, c):
    assert a.keys() == c.keys()
    return {
        prefix + k: p
        for k in a
        for prefix, p in (
            ("left_", a[k]),
            ("right_", c[k]),
            ("average_", 0.5 * (a[k] + c[k])),
        )
    }


def average_gain(a, c, y):
    d = 0.25 * (a - c) ** 2
    realized = 0.5 * ((a - y) ** 2 + (c - y) ** 2) - (0.5 * (a + c) - y) ** 2
    np.testing.assert_allclose(d, realized, rtol=0, atol=1e-14)
    return {
        "maxGap": float(np.max(abs(a - c))),
        "meanGap": float(abs(a - c).mean()),
        "gain": float(d.mean()),
    }


def grade(arms, keys, y, phase, flags, counts):
    assert all(
        p.shape == y.shape and p.min() >= 0 and p.max() <= 1 for p in arms.values()
    )
    loss = {k: (v - y) ** 2 for k, v in arms.items()}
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
    protection = {
        k: {g: float((loss[k] - main)[m].mean()) for g, m in masks.items()}
        for k in ("posterior", "prior_compat")
    }
    guard = max(excess.values()) <= 0.0005 and all(
        min(v.values()) >= 0 for v in protection.values()
    )
    vs = {
        k: trial.grade.compare(v - main, counts)
        for k, v in loss.items()
        if k != PRIMARY
    }
    skip = {"left_" + model.PRIMARY, "right_" + model.PRIMARY}
    passed = guard and all(
        v["gain"] >= 0.0005 and v["bounds"][0] > 0 and min(v["families"]) > 0
        for k, v in vs.items()
        if k not in skip
    )
    diag = {k: average_gain(arms["left_" + k], arms["right_" + k], y) for k in keys}
    assert diag["prior_compat"]["maxGap"] < 1e-9
    return {
        "pass": passed,
        "guard": guard,
        "protection": protection,
        "knownExcess": excess,
        "symmetry": diag,
        "vs": vs,
        "brier": {k: float(v.mean()) for k, v in loss.items()},
        "attribution": earlier.earlier.attribution(arms, y, phase, flags),
    }


def report(head):
    trial.verify.publication(
        [
            train.PATH,
            train.symmetry.PATH,
            train.prev.PATH,
            model.PATH,
            trial.panel.DIRECT,
            REF,
            Path(__file__),
            *[
                Path(m.__file__)
                for m in (
                    train,
                    train.symmetry,
                    earlier,
                    earlier.earlier,
                    train.prev,
                    model,
                    trial,
                )
            ],
        ],
        head,
    )
    doc = b.fresh.read(train.PATH)
    a, c = verify(doc)
    ref = json.loads(REF.read_bytes())
    prior = b.fresh.read(train.prev.PATH)
    assert digest(prior) == ref["predictions"]
    prev = earlier.verify(prior)
    original, base, y, phase, match = earlier.load()
    for key in a.keys() & base.keys():
        np.testing.assert_array_equal(a[key], base[key])
    arms = base | prev | combine(a, c)
    assert len(arms) == 47 + 3 * 29
    counts = trial.grade.draws()
    panels = {}
    for label, start in (("usual", 0), ("shifted", 8)):
        sl = slice(start, start + 8)
        assert (
            trial.grade.grade(
                y[sl], match[sl], phase[sl], {k: v[sl] for k, v in base.items()}, counts
            )
            == original["panels"][label]
        )
        row = grade(
            {k: v[sl] for k, v in arms.items()},
            a.keys(),
            y[sl],
            phase[sl],
            match[sl],
            counts,
        )
        assert all(
            row["brier"][k] == v for k, v in ref["panels"][label]["brier"].items()
        )
        panels[label] = row
    return {
        "run": 1459,
        "primary": PRIMARY,
        "publication": head,
        "predictions": digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("publication")
    args = p.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(report(args.publication))
