"""R1259–1260. Fit stopping rules excluding a whole family, then replay."""

import argparse
import json

import numpy as np
import rtm_trust_stages as stage
import torch

score, b = stage.score, stage.b
PATH = stage.root / "rtm-autoresearch-1259-holdout.json"
FAMILY = (np.arange(128) // 16) % 4


def fit(x, gain):
    first = max(stage.split_search(x, gain), key=lambda row: row["gain"])
    second = stage.search(x, gain, first["rules"])
    return {"switch": first, "sequence": second}


def choose(x, rules):
    n, t = x["risk"].shape
    assert len(rules) == t - 1
    return [
        next((j for j, (key, cut) in enumerate(rules) if x[key][i, j] >= cut), t - 1)
        for i in range(n)
    ]


def subset(x, mask):
    return {key: a[mask] for key, a in x.items()}


def fold(features, gain, family):
    test = FAMILY == family
    assert test.sum() == 32 and (test[::2] == test[1::2]).all()
    rows = fit(subset(features, ~test), gain[~test])
    for row in rows.values():
        assert row.pop("actions") == choose(subset(features, ~test), row["rules"])
        row["held"] = choose(subset(features, test), row["rules"])
    return rows


def build(x, g):
    folds = [fold(x, g, k) for k in range(4)]
    return {"run": 1259, "source": score.LOCK, "folds": folds, "primary": "sequence"}


def evaluate(plan, x, doc, diff, reason, phase):
    assert plan["source"] == score.LOCK and len(plan["folds"]) == 4
    index = {
        k: np.array([r["pick"][k] for r in doc["entries"]])
        for k in ("risk_25", "conflict")
    }
    assert choose(x, [("risk", 0.25)] * 7) == index["risk_25"].tolist()
    for key in ("switch", "sequence"):
        ix = np.full(128, -1)
        for k, block in enumerate(plan["folds"]):
            row = block[key]
            mask = FAMILY == k
            ix[mask] = choose(subset(x, mask), row["rules"])
            assert ix[mask].tolist() == row["held"]
        assert ix.min() >= 0 and ix.max() < 8
        index[key] = ix
    gains = {"off": np.zeros_like(phase, dtype=float)}
    rows = {}
    for name, ix in index.items():
        z = diff[np.arange(128), ix]
        gains[name] = z
        r = reason[np.arange(128), ix]
        rows[name] = {
            "gain": float(z.mean()),
            "cause": float(r[np.isin(phase, [1, 2])].mean()),
            "fault": float(z[phase == 2].mean()),
            "returned": float(z[phase >= 3].mean()),
            "counts": np.bincount(ix, minlength=8).tolist(),
        }
    prior = json.loads((stage.root / "rtm-autoresearch-1254-windows.json").read_bytes())
    for k in ("risk_25", "conflict"):
        for m in ("gain", "cause", "fault", "returned"):
            assert abs(rows[k][m] - prior["arms"][k + "_persist"][m]) < 1e-12
    for name, vs in zip(
        gains, score.compare_all(np.stack(list(gains.values()))), strict=True
    ):
        if name == "off":
            continue
        row = rows[name]
        row["comparisons"] = {k: v for k, v in zip(gains, vs, strict=True) if k != name}
        row["pass"] = (
            all(v["pass"] for v in row["comparisons"].values())
            and min(row[m] for m in ("cause", "fault", "returned")) >= 0
        )
    return {
        "run": 1260,
        "newTargets": 0,
        "eligible": False,
        "source": stage.digest(plan),
        "rows": rows,
        "pass": rows[plan["primary"]]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--score")
    args = parser.parse_args()
    x, doc, diff, reason, phase = stage.data()
    if args.score:
        plan = json.loads(PATH.read_bytes())
        assert stage.digest(plan) == args.score
        b.decoder.print_report(evaluate(plan, x, doc, diff, reason, phase))
    else:
        plan = build(x, diff.mean(-1))
        with PATH.open("x") as stream:
            json.dump(plan, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(stage.digest(plan))
