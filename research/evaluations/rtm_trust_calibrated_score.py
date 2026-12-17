"""R1451. Rescore prefixes using frozen R1450 and R1445 predictions only."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_calibrated_stop as policy
import rtm_trust_shift_prefix_score as earlier
import torch

trial, prior, b, digest = policy.trial, policy.prior, policy.b, policy.digest
grade = trial.grade
KEY = "93ad69404d8705167fac6931ea310c094376248a99b001a80478f4f129e2c2b2"


def score(y, flags, arms, cost, counts):
    costs = {k: (p - y) ** 2 for k, p in arms.items()}

    def compare(x):
        return grade.prior.compare(grade.paired(np.broadcast_to(x, y.shape)), counts)

    base = "calibrated"
    vs = {k: compare((v - cost[base])[..., None]) for k, v in cost.items() if k != base}
    tool = {k: compare(v - costs[base]) for k, v in costs.items() if k != base}
    keys = [
        "stop",
        "blind",
        "no_past",
        "sign",
        *[f"fixed{i}" for i in range(9)],
        *[f"continuous{i}" for i in range(9)],
    ]
    passed = (
        all(grade.wins(vs[k]) for k in keys)
        and min(tool[k]["gain"] for k in ("stop", "continuous8")) >= 0
    )
    return {
        "pass": passed,
        "vs": vs,
        "toolVs": tool,
        "linkedCount": int(flags.sum()),
        "brier": {k: float(v.mean()) for k, v in costs.items()},
    }


def report(head):
    trial.verify.publication([policy.PATH, Path(policy.__file__)], head)
    doc = b.fresh.read(policy.PATH)
    assert digest(doc) == KEY
    seal, old, _ = earlier.verify()
    ref = json.loads((trial.root / "rtm-autoresearch-1445-trial.json").read_bytes())
    assert ref["commitment"] == digest(seal)
    items, inputs, _, key = trial.load()
    assert key == seal["main"]
    assert doc == policy.forecast(b.fresh.read(prior.panel.INPUT), *policy.training())
    labels, flags = [], []
    for item, p in zip(items, inputs, strict=True):
        v = item["version"]
        path = trial.target(v)
        assert trial.sha(path) == ref["targets"][str(v)]
        arc = b.fresh.read(path)
        assert arc["publication"] == ref["publication"]
        labels.append(trial.decode(item, p, arc, key)[0])
        with trial.fresh.active(v):
            flags.append(
                list(trial.layout.assigned(v, item["data"], "target", verify=True))
            )
    y, matches = np.stack(labels), np.array(flags, dtype=bool)
    assert y.shape == (32, 8, 64) and matches.shape == (32, 8)
    assert set(doc["rates"]).isdisjoint(old["rates"])
    rates, sizes, arms = [
        {
            k: np.asarray(z[k])
            for z in (doc[name], old[name])
            for k in z
            if k in doc["rates"] or k in old["rates"]
        }
        for name in ("rates", "sizes", "tool")
    ]
    assert set(rates) == set(sizes) == set(arms) and len(arms) == 34
    risk = {k: (p[:, None] - matches) ** 2 for k, p in rates.items()}
    cost = {k: v + policy.COST * sizes[k][:, None] for k, v in risk.items()}
    panels = {}
    counts = grade.prior.draws()
    for name, s in grade.ERAS.items():
        row = score(
            y[s],
            matches[s],
            {k: a[s] for k, a in arms.items()},
            {k: z[s] for k, z in cost.items()},
            counts,
        )
        row["summary"] = {
            k: {
                "checks": float(sizes[k][s].mean()),
                "link": float(risk[k][s].mean()),
                "cost": float(cost[k][s].mean()),
                "tool": row["brier"][k],
            }
            for k in arms
        }
        for k in old["rates"]:
            assert row["summary"][k] == ref["panels"][name]["summary"][k]
        row["pass"] = row["pass"] and row["summary"]["calibrated"]["checks"] < 8
        panels[name] = row
    return {
        "run": 1451,
        "publication": head,
        "predictions": KEY,
        "reusedTargets": 16384,
        "newTargets": 0,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("publication")
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(report(args.publication))
