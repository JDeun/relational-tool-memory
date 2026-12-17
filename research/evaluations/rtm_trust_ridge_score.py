"""R1405. Reproduce direct controls and evaluate the regularized write against R1403."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_bounded_score as prev
import rtm_trust_context_score as old
import rtm_trust_ridge as model
import torch

fit, ctx, train = model.fit, model.ctx, model.prior
prior = old.prior


def verify(doc, parent):
    assert fit.digest(parent) == doc["parent"] == model.bounded.LOCK
    assert doc["revision"] == fit.qwen.checkpoint.REVISION and doc["source"] == fit.LOCK
    assert doc["shape"] == [6, 248320] and doc["ordinary"] == 0 and doc["valid"]
    assert doc["scale"] == ctx.SCALE and max(doc["checks"].values()) <= 1e-6
    cache = parent["cache"]
    hidden = torch.tensor(cache["hidden"])
    assert doc["radius"] == float(hidden.norm(dim=1).min() / 4)
    source = fit.inputs()
    x, s = ctx.inputs(source["held"])
    arms = {}
    for key in ("True", "False"):
        gg = torch.tensor(cache["tables"][key]["gradients"])
        basis, info = model.directions(gg)
        assert doc["tables"][key] == dict(info, basis=basis.tolist())
    direct = model.direct(
        torch.tensor(doc["tables"]["False"]["basis"]),
        torch.tensor(cache["tables"]["False"]["gradients"]),
        doc["radius"],
    )
    for k, v in doc["outputs"].items():
        if k in direct:
            same = train.train(source, direct[k])
            for field in ("matrix", "loss", "pred", "s"):
                assert same[field] == v[field]
        else:
            swap = k == "ridge_rolled"
            u = torch.tensor(doc["tables"][str(swap)]["basis"])
            assert (
                model.bounded.lengths(
                    x, torch.tensor(v["matrix"]), u, doc["radius"], hidden
                )
                == doc["sizes"][k]
            )
        assert len(v["loss"]) == 256 and np.isfinite(v["loss"]).all()
        torch.testing.assert_close(
            fit.predict(x, s, torch.tensor(v["s"])),
            torch.tensor(v["pred"]),
            rtol=0,
            atol=1e-6,
        )
        arms[k] = np.asarray(v["pred"])
    ctr = doc["controls"]
    assert doc["diagnostics"] == model.diagnostics(doc["outputs"], ctr)
    w = torch.tensor(doc["outputs"][model.MAIN]["matrix"])
    ref = fit.infer(x, s, direct["ridge_direct"], w)[0]
    for k, q in (
        ("ridge_tangent", ref),
        ("off", parent["controls"]["off"]),
        ("withdrawn", parent["controls"]["withdrawn"]),
        ("restore", arms[model.MAIN]),
    ):
        np.testing.assert_allclose(ctr[k], q, rtol=0, atol=1e-6)
    for k in ("ridge_tangent", "ridge_reverse"):
        arms[k] = np.asarray(ctr[k])
    for a, b in zip(doc["hooks"], parent["hooks"], strict=True):
        assert a["state"] == b["state"] and a["id"] == b["id"]
        assert abs(a["full"] - arms[model.MAIN][a["id"]]) <= 1e-5 and a["error"] <= 1e-5
    assert len(arms) == 6
    return {k: p.reshape(8, 32, 64) for k, p in arms.items()}


def report(head):
    prior.prior.trial.verify.publication(
        [
            model.PATH,
            train.PATH,
            Path(model.__file__),
            Path(train.__file__),
            Path(ctx.__file__),
            Path(__file__),
        ],
        head,
    )
    doc = fit.b.fresh.read(model.PATH)
    parent = fit.b.fresh.read(train.PATH)
    new = verify(doc, parent)
    raw = fit.b.fresh.read(model.bounded.PATH)
    assert (
        fit.digest(raw)
        == "781669687996470c421c20e68e1317e9a375b6f84b1cc7e7472b0d3f53355665"
    )
    capped = prev.verify(raw, parent)
    uncapped = old.verify(parent)
    earlier, ok, _ = prior.predictions()
    assert ok
    base, y, phase, match = prior.prior.targets()
    arms = base | earlier | uncapped | capped | new
    assert len(arms) == 53
    links = json.loads(prior.share.SHARE.read_bytes())
    assert (
        fit.digest(links)
        == json.loads(
            (fit.data.root / "rtm-autoresearch-1375-share.json").read_bytes()
        )["links"]
    )
    groups = links["trials"]["1347"]["components"]
    count = prior.prior.archive.old.draws()
    pairs = prior.share.draws()
    panels = {}
    ref = json.loads(
        (fit.data.root / "rtm-autoresearch-1403-bounded.json").read_bytes()
    )
    for label, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        z = {k: p[sl] for k, p in arms.items()}
        row = prior.prior.evaluate(z, y[sl], phase[sl], match[sl], count, model.MAIN)
        assert all(
            row["brier"][k] == v for k, v in ref["panels"][label]["brier"].items()
        )
        ids = prior.share.design(
            [[a - i * 32, b - i * 32] for a, b in groups if i * 32 <= a < (i + 4) * 32]
        )
        costs = {k: (p - y[sl]) ** 2 for k, p in z.items()}
        row["sensitivity"] = {
            k: prior.share.audit(v - costs[model.MAIN], ids, pairs)
            for k, v in costs.items()
            if k != model.MAIN
        }
        assert all(
            abs(row["vs"][k]["gain"] - v["gain"]) < 1e-12
            for k, v in row["sensitivity"].items()
        )
        row["vsBoundedByLink"] = [
            float((costs["bounded"] - costs[model.MAIN])[m].mean())
            for m in (match[sl], ~match[sl])
        ]
        panels[label] = row
    return {
        "run": 1405,
        "publication": head,
        "predictions": fit.digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": all(r["pass"] for r in panels.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("publication")
    torch.set_num_threads(4)
    fit.b.decoder.print_report(report(p.parse_args().publication))
