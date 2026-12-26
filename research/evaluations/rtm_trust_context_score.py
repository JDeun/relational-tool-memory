"""R1400. Evaluate published state-conditioned predictions on R1347 only."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_context_fit as train
import rtm_trust_local_teacher_score as prior
import torch

fit, ctx = train.fit, train.context
b, digest = fit.b, fit.digest


def verify(doc):
    assert doc["revision"] == fit.qwen.checkpoint.REVISION and doc["source"] == fit.LOCK
    assert doc["scale"] == ctx.SCALE and doc["prompts"] == [
        ctx.prompt(i) for i in range(8)
    ]
    assert doc["shape"] == [6, 248320] and doc["ordinary"] == 0
    assert doc["cache"]["baseline"] <= 1e-4
    assert set(doc["cache"]["tables"]) == {"False", "True"}
    for t in doc["cache"]["tables"].values():
        u, gap = ctx.basis(torch.tensor(t["gradients"]))
        torch.testing.assert_close(u, torch.tensor(t["basis"]), rtol=0, atol=1e-6)
        assert gap <= 1e-5 and t["gap"] <= 1e-5
    source = fit.inputs()
    x, s = ctx.inputs(source["held"])
    arms = {}
    for k, v in doc["outputs"].items():
        if k in train.DIRECT:
            fresh = train.train(source, train.DIRECT[k])
            for field in ("matrix", "loss", "pred", "s"):
                assert fresh[field] == v[field]
        assert len(v["loss"]) == 256 and np.isfinite(v["loss"]).all()
        p = fit.predict(x, s, torch.tensor(v["s"]))
        torch.testing.assert_close(p, torch.tensor(v["pred"]), rtol=0, atol=1e-6)
        arms[k] = np.asarray(v["pred"])
    w = torch.tensor(doc["outputs"][train.MAIN]["matrix"])
    ctr = doc["controls"]
    assert doc["bounds"] == train.limits(doc["outputs"], ctr)
    for k, q in (
        ("context_tangent", fit.predict(x, s, ctx.linear(x, w))),
        ("off", fit.predict(x, s, torch.zeros_like(s))),
        ("withdrawn", (x[:, 3] + 1) / 2),
        ("restore", arms[train.MAIN]),
    ):
        np.testing.assert_allclose(ctr[k], q, rtol=0, atol=1e-6)
    for k in ("context_reverse", "context_tangent"):
        arms[k] = np.asarray(ctr[k])
    ids = []
    for i in range(8):
        rows = torch.where(x[:, 8] == i)[0]
        ids.extend([int(rows[0]), int(rows[x[rows, 5].argmax()])])
    assert [a["id"] for a in doc["hooks"]] == ids
    for a in doc["hooks"]:
        assert a["state"] == int(x[a["id"], 8])
        assert abs(a["full"] - arms[train.MAIN][a["id"]]) <= 1e-5 and a["error"] <= 1e-5
    assert doc["valid"] and max(doc["checks"].values()) <= 1e-6 and len(arms) == 6
    return {k: p.reshape(8, 32, 64) for k, p in arms.items()}


def report(head):
    prior.prior.trial.verify.publication(
        [
            train.PATH,
            Path(train.__file__),
            Path(ctx.__file__),
            Path(fit.__file__),
            Path(train.bound.__file__),
        ],
        head,
    )
    doc = b.fresh.read(train.PATH)
    new = verify(doc)
    prev, ok, _ = prior.predictions()
    assert ok
    base, y, phase, match = prior.prior.targets()
    arms = base | prev | new
    assert len(arms) == 41
    links = json.loads(prior.share.SHARE.read_bytes())
    assert (
        digest(links)
        == json.loads(
            (fit.data.root / "rtm-autoresearch-1375-share.json").read_bytes()
        )["links"]
    )
    groups = links["trials"]["1347"]["components"]
    count = prior.prior.archive.old.draws()
    pairs = prior.share.draws()
    panels = {}
    for label, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        z = {k: p[sl] for k, p in arms.items()}
        row = prior.prior.evaluate(z, y[sl], phase[sl], match[sl], count, train.MAIN)
        ids = prior.share.design(
            [[a - i * 32, b - i * 32] for a, b in groups if i * 32 <= a < (i + 4) * 32]
        )
        costs = {k: (p - y[sl]) ** 2 for k, p in z.items()}
        row["sensitivity"] = {
            k: prior.share.audit(v - costs[train.MAIN], ids, pairs)
            for k, v in costs.items()
            if k != train.MAIN
        }
        assert all(
            abs(row["vs"][k]["gain"] - v["gain"]) < 1e-12
            for k, v in row["sensitivity"].items()
        )
        row["vsInteractionByLink"] = [
            float((costs["interaction"] - costs[train.MAIN])[m].mean())
            for m in (match[sl], ~match[sl])
        ]
        panels[label] = row
    return {
        "run": 1400,
        "publication": head,
        "predictions": digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": all(r["pass"] for r in panels.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("publication")
    torch.set_num_threads(4)
    b.decoder.print_report(report(p.parse_args().publication))
