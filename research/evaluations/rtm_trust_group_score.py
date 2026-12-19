"""R1454. Factorial comparisons on the already examined R1347 development set."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_group_fit as model
import rtm_trust_query_score as old
import torch

local, fit, b, digest = old.local, old.fit, old.b, old.digest
share = old.prior.prior.share
REPORT = old.root / "rtm-autoresearch-1449-query.json"
PRIMARY = model.PRIMARY


def verify(doc, previous):
    assert doc["run"] == 1453 and doc["primary"] == PRIMARY
    assert doc["labels"] == model.FLAGS and doc["source"] == fit.LOCK
    for k in ("revision", "basis", "prompt", "ordinary", "shape"):
        assert doc[k] == previous[k]
    assert set(doc["checks"]) == {"off", "empty", "withdraw", "restore"}
    assert max(doc["checks"].values()) <= 1e-6
    assert max(doc["probe"][k] for k in ("zero", "error", "gradient")) <= 1e-6
    assert set(doc["learned"]) == set(model.READ)
    assert set(doc["predictions"]) == set(model.READ | model.ABLATE)
    data = fit.inputs()
    x, odds = fit.make(data["held"])
    linked = model.flags(fit.make(data["train"])[0])
    groups = linked[torch.tensor(data["order"])].sum(1)
    assert groups.min() > 0 and groups.max() < 128
    for key, arm in doc["learned"].items():
        matrix = torch.tensor(arm["matrix"])
        assert matrix.shape == (8, 8) and matrix.isfinite().all() and matrix.norm() > 0
        trace = np.array(arm["trace"])
        assert trace.shape == (256, 3) and np.isfinite(trace).all()
        if key != "mean_trust":
            expected = 0.001 * (
                np.logaddexp(trace[:, 1] * 1000, trace[:, 2] * 1000) - np.log(2)
            )
            np.testing.assert_allclose(trace[:, 0], expected, atol=1e-7, rtol=1e-6)
        if model.READ[key] in fit.KINDS:
            p = fit.predict(x, odds, fit.direct(model.READ[key], x, matrix))
            np.testing.assert_allclose(
                p.numpy(), doc["predictions"][key], atol=1e-6, rtol=0
            )
    hook = doc["hooks"]
    assert (
        hook["ids"] == previous["hooks"]["ids"]
        and hook["error"] <= 1e-5
        and hook["zero"] <= 1e-8
    )
    pred = {k: np.asarray(v) for k, v in doc["predictions"].items()}
    np.testing.assert_allclose(
        pred[PRIMARY][hook["ids"]], hook["full"], atol=1e-5, rtol=0
    )
    a, c = ((x.numpy()[:, 2:4] + 1) / 2).T
    for key, p in pred.items():
        assert p.shape == (16384,) and p.min() >= 0 and p.max() <= 1
        if key != "group_tool":
            assert np.all(p >= np.minimum(a, c) - 1e-7) and np.all(
                p <= np.maximum(a, c) + 1e-7
            )
    return {k: v.reshape(8, 32, 64) for k, v in pred.items()}


def breakdown(costs, phase, matched):
    masks = {
        "matched": matched,
        "wrong": ~matched,
        **{f"phase{i}": phase == i for i in range(5)},
    }
    arms = ["query_write", "group_tool", "mean_trust", PRIMARY]
    result = {}
    for key, cost in costs.items():
        delta = costs["posterior"] - cost
        result[key] = {k: float(delta[m].mean()) for k, m in masks.items()}
    # Change in gain due to joint routing and risk beyond additive effects.
    interaction = costs[arms[1]] + costs[arms[2]] - costs[arms[0]] - costs[arms[3]]
    return result, {
        "all": float(interaction.mean()),
        **{k: float(interaction[m].mean()) for k, m in masks.items()},
    }


def attribution(z, y, phase, matched):
    # Reference uses true linkage but is itself only a forecast.
    t = np.where(matched[..., None], z["force"], z["ignore"])
    base = z["posterior"]
    prev = np.zeros_like(phase)
    prev[..., 1:] = phase[..., :-1]
    rule = (prev == 1) & (phase == 3)
    channel = (prev == 2) & (phase == 4)
    assert rule.sum() == (phase == 3).any(-1).sum() > 0
    assert channel.sum() == (phase == 4).any(-1).sum() > 0
    out = {}
    for name, p in z.items():
        toward = (base - t) ** 2 - (p - t) ** 2
        residual = 2 * (base - p) * (t - y)
        np.testing.assert_allclose(
            toward + residual, (base - y) ** 2 - (p - y) ** 2, rtol=0, atol=1e-14
        )
        out[name] = {
            key: {
                "count": int(toward[mask].size),
                "towardReference": float(toward[mask].mean()),
                "residual": float(residual[mask].mean()),
            }
            for key, mask in (
                ("all", slice(None)),
                ("matched", matched),
                ("wrong", ~matched),
                ("ruleReturn", phase == 3),
                ("ruleFirst", rule),
                ("channelReturn", phase == 4),
                ("channelFirst", channel),
            )
        }
    return out


def report(head):
    local.trial.verify.publication(
        [
            model.PATH,
            model.teacher.INPUT,
            old.train.PATH,
            fit.data.PATH,
            REPORT,
            *[
                Path(mod.__file__)
                for mod in (
                    model,
                    model.teacher,
                    old,
                    old.train,
                    old.train.write,
                    old.train.train,
                    fit,
                    local,
                    share,
                )
            ],
            Path(__file__),
        ],
        head,
    )
    previous = b.fresh.read(old.train.PATH)
    ref = json.loads(REPORT.read_bytes())
    assert (
        digest(previous)
        == ref["predictions"]
        == "483b557131cdaf562d243840e1a8b4cb05f394aed8b0eba7fa46e7a05c49312c"
    )
    prior = old.check(previous)
    doc = b.fresh.read(model.PATH)
    new = verify(doc, previous)
    base, y, phase, match = old.controls()
    arms = base | prior | new
    assert len(arms) == 77
    links = json.loads(share.SHARE.read_bytes())
    assert (
        digest(links)
        == json.loads((old.root / "rtm-autoresearch-1375-share.json").read_bytes())[
            "links"
        ]
    )
    groups = links["trials"]["1347"]["components"]
    counts, pairs = local.archive.old.draws(), share.draws()
    panels = {}
    for label, i in (("usual", 0), ("shifted", 4)):
        s = slice(i, i + 4)
        z = {k: v[s] for k, v in arms.items()}
        row = local.evaluate(z, y[s], phase[s], match[s], counts, PRIMARY)
        assert {k: v for k, v in row["brier"].items() if k not in new} == ref["panels"][
            label
        ]["brier"]
        ids = share.design(
            [[a - i * 32, c - i * 32] for a, c in groups if i * 32 <= a < (i + 4) * 32]
        )
        losses = {k: (v - y[s]) ** 2 for k, v in z.items()}
        row["sensitivity"] = {
            k: share.audit(v - losses[PRIMARY], ids, pairs)
            for k, v in losses.items()
            if k != PRIMARY
        }
        for k, v in row["sensitivity"].items():
            assert abs(v["gain"] - row["vs"][k]["gain"]) < 1e-12
        row["vsPosterior"], row["interaction"] = breakdown(losses, phase[s], match[s])
        row["attribution"] = attribution(z, y[s], phase[s], match[s])
        panels[label] = row
    return {
        "run": 1454,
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
    torch.set_num_threads(4)
    b.decoder.print_report(report(args.publication))
