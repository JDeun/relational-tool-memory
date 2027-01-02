"""R1449. Compare published writes on R1347 and reproduce the R1405 baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_query_fit as train
import rtm_trust_ridge_score as prior
import torch

local, fit, b, digest = prior.prior.prior, train.fit, train.b, train.digest
root = fit.data.root
REPORT = root / "rtm-autoresearch-1405-ridge.json"


def controls():
    ref = json.loads(REPORT.read_text())
    assert ref["publication"] == "fe76a33e1556056462b51f9feb3b8a69a4876229"
    raw = b.fresh.read(prior.model.PATH)
    assert (
        digest(raw)
        == ref["predictions"]
        == "688779e5b9ced7ecdb73e0dce477218af0ee75bc7bc969f5b3dea1c4e06b76e8"
    )
    parent = b.fresh.read(prior.train.PATH)
    ridge = prior.verify(raw, parent)
    bounded = b.fresh.read(prior.model.bounded.PATH)
    assert (
        digest(bounded)
        == "781669687996470c421c20e68e1317e9a375b6f84b1cc7e7472b0d3f53355665"
    )
    cap = prior.prev.verify(bounded, parent)
    ctx = prior.old.verify(parent)
    earlier, ok, _ = prior.prior.predictions()
    assert ok
    base, y, phase, match = local.targets()
    arms = base | earlier | ctx | cap | ridge
    assert len(arms) == 53
    for name, i in (("usual", 0), ("shifted", 4)):
        s = slice(i, i + 4)
        assert ref["panels"][name]["brier"] == {
            k: float(((v[s] - y[s]) ** 2).mean()) for k, v in arms.items()
        }
    return arms, y, phase, match


def check(doc):
    assert (
        doc["run"] == 1448
        and doc["source"] == fit.LOCK
        and doc["previous"] == train.previous.LOCK
    )
    assert (
        doc["revision"] == fit.qwen.checkpoint.REVISION
        and doc["primary"] == train.PRIMARY
    )
    assert (
        doc["prompt"] == train.write.PROMPT
        and doc["ordinary"] == 0
        and doc["shape"] == [6, 248320]
    )
    assert (
        set(doc["checks"]) == {"off", "restore", "withdraw", "empty"}
        and max(doc["checks"].values()) <= 1e-6
    )
    assert max(doc["probe"][k] for k in ("zero", "error", "gradient")) <= 1e-6
    assert set(doc["learned"]) == set(train.KINDS)
    for v in doc["learned"].values():
        m = np.array(v["matrix"])
        assert m.shape == (8, 8) and np.isfinite(m).all() and np.linalg.norm(m) > 0
        assert len(v["loss"]) == 256 and np.isfinite(v["loss"]).all()
    p = doc["predictions"]
    assert doc["bounds"] == train.limits(p)
    for k, vals in p.items():
        assert (
            len(vals) == 16384
            and min(vals) >= 0
            and max(vals) <= 1
            and np.isfinite(vals).all()
        )
    x, _ = fit.make(fit.inputs()["held"])
    hook = doc["hooks"]
    ids = [
        j * 2048 + k
        for j in range(8)
        for k in (0, int(x[j * 2048 : (j + 1) * 2048, 5].argmax()))
    ]
    assert ids == hook["ids"] and hook["error"] <= 1e-5 and hook["zero"] <= 1e-8
    np.testing.assert_allclose(
        np.asarray(p[train.PRIMARY])[ids], hook["full"], atol=1e-5, rtol=0
    )
    _, matrices = train.previous.weights()
    for k in fit.KINDS:
        expected = train.train.adjust(x, fit.direct(k, x, matrices[k]))
        np.testing.assert_allclose(
            p["adjust_" + k], expected.numpy(), atol=1e-6, rtol=0
        )
    return {k: np.array(v).reshape(8, 32, 64) for k, v in p.items()}


def report(head):
    deps = [
        train.PATH,
        fit.data.PATH,
        train.train.PATH,
        REPORT,
        *[
            Path(t.__file__)
            for t in (
                train,
                train.write,
                train.write.base,
                train.write.precision,
                train.previous,
                train.train,
                prior,
                fit,
                local,
            )
        ],
        Path(__file__),
    ]
    local.trial.verify.publication(deps, head)
    doc = b.fresh.read(train.PATH)
    new = check(doc)
    base, y, phase, match = controls()
    arms = base | new
    assert len(arms) == 66
    share = prior.prior.share
    links = json.loads(share.SHARE.read_bytes())
    assert (
        digest(links)
        == json.loads((root / "rtm-autoresearch-1375-share.json").read_bytes())["links"]
    )
    groups = links["trials"]["1347"]["components"]
    counts, pairs = local.archive.old.draws(), share.draws()
    panels = {}
    for label, i in (("usual", 0), ("shifted", 4)):
        s = slice(i, i + 4)
        z = {k: v[s] for k, v in arms.items()}
        row = local.evaluate(z, y[s], phase[s], match[s], counts, train.PRIMARY)
        ids = share.design(
            [[a - i * 32, c - i * 32] for a, c in groups if i * 32 <= a < (i + 4) * 32]
        )
        loss = {k: (v - y[s]) ** 2 for k, v in z.items()}
        row["sensitivity"] = {
            k: share.audit(v - loss[train.PRIMARY], ids, pairs)
            for k, v in loss.items()
            if k != train.PRIMARY
        }
        for k, v in row["sensitivity"].items():
            assert abs(v["gain"] - row["vs"][k]["gain"]) < 1e-12
            if k in doc["bounds"]:
                assert v["gain"] <= doc["bounds"][k][i // 4] + 1e-12
        panels[label] = row
    return {
        "run": 1449,
        "publication": head,
        "predictions": digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "primary": train.PRIMARY,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("publication")
    args = parser.parse_args()
    torch.set_num_threads(4)
    b.decoder.print_report(report(args.publication))
