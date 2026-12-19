"""R1358. Reuse the signed R1347 outcome once, requiring the same publication."""

import json
from pathlib import Path

import numpy as np
import rtm_trust_compatibility as study
import torch

trial, plan, b = study.trial, study.plan, study.b
old = trial.study.old
LOCK = "0a97411f55554088df4f6e01efa740e41342cdf5cd5c4c2c35ba32f2fdc74f1d"
BASE = "2fd43e3107a71bab00d436e5da3cbfda5fb4fe3a86443edbdb14d84e7b66428f"


def grade(y, linked, forecasts, reference, counts):
    order = old.indices(linked)
    assert y.shape == (4, 32, 64) and np.isin(y, [0, 1]).all()
    assert set(forecasts) == {"compat", "neutral", "double", "sqrt", "past"}
    assert all(
        p.shape == y.shape and p.min() >= 0 and p.max() <= 1 for p in forecasts.values()
    )
    np.testing.assert_allclose(
        forecasts["neutral"], reference["posterior"], rtol=0, atol=1e-12
    )
    known = np.where(linked[..., None], reference["force"], reference["ignore"])
    cost = {k: (y - p) ** 2 for k, p in (forecasts | {"known": known}).items()}
    main = cost["compat"]
    excess = main - cost["known"]
    summary = {
        k: float(excess[mask].mean())
        for k, mask in (("matched", linked), ("wrong", ~linked))
    }
    vs = {
        k: {
            label: old.compare((v - main)[..., sl], order, counts)
            for label, sl in (
                ("all", slice(None)),
                ("early", slice(8)),
                ("later", slice(8, None)),
            )
        }
        for k, v in cost.items()
        if k != "compat"
    }
    test = vs["neutral"]["all"]
    passed = (
        test["gain"] >= 0.0005
        and test["bounds"][0] > 0
        and min(test["families"]) > 0
        and max(summary.values()) <= 0.0005
    )
    return {
        "pass": passed,
        "excess": summary,
        "vs": vs,
        "brier": {k: float(v.mean()) for k, v in cost.items()},
        "early": {k: float(v[..., :8].mean()) for k, v in cost.items()},
    }


def report():
    archive = b.fresh.read(study.PATH)
    assert study.digest(archive) == LOCK
    base = json.loads((plan.root / "rtm-autoresearch-1347-trial.json").read_text())
    items, forecasts, key = trial.load()
    assert key == base["commitment"] == BASE
    head = trial.verify.publication(
        [study.PATH, Path(study.__file__), trial.SEAL, *trial.files()],
        base["publication"],
    )
    flags, targets = [], []
    for i, (item, aux) in enumerate(zip(items, archive["entries"], strict=True)):
        v = item["version"]
        assert (
            aux["version"] == v
            and trial.sha(trial.target(v)) == base["targets"][str(v)]
        )
        doc = b.fresh.read(trial.target(v))
        assert doc["publication"] == head
        targets.append(trial.decode(v, item, doc, key)[0])
        with plan.fresh.active(v):
            flags.append(plan.panel.source.plan.paths.audit.assignment(i, item)[2])
    counts = old.draws()
    panels = {}
    for k, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        paths = {
            name: np.stack([a["forecasts"][name] for a in archive["entries"][sl]])
            for name in archive["entries"][0]["forecasts"]
        }
        prior = {
            name: np.stack([a["predictions"][name] for a in forecasts[sl]])
            for name in ("force", "ignore", "posterior")
        }
        panels[k] = grade(
            np.stack(targets[sl]), np.asarray(flags[sl], bool), paths, prior, counts
        )
        for ours, theirs in (("neutral", "posterior"), ("known", "known")):
            assert (
                abs(panels[k]["brier"][ours] - base["panels"][k]["brier"][theirs])
                < 1e-12
            )
    return {
        "run": 1358,
        "publication": head,
        "base": BASE,
        "lock": LOCK,
        "newTargets": 0,
        "reused": 16384,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
