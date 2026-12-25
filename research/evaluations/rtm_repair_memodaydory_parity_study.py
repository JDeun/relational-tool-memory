"""Evaluate conditional predictions using the support partition only."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_grid_bayes import posterior
from rtm_repair_memodaydory_parity_signal import infer

REG = "0bdfc9615eb8309849d2889405be34123e110e5f"
HISTORY = {
    "first.json": "5c9520147dfa86130a612d972a8ad4f35620cea713909c2204989dd8a539dfba",
    "second.json": "97229b4f1dc1ce427626429019a31bf9347b5349f3594ed7dc7f332855a15639",
    "third.json": "9ad6afd08b450338457bac102f0182576637cf03a0f0609a9e3d80ab60b2a0bf",
}
SOURCE = "rtm-dory2-grid-6799c5584"
EFFECTS = ("affine", "exact", "mixture", "iid", "frequency", "nearest", "subset")
NAMES = (*EFFECTS, "conditional", "marginal", "copy", "opposite")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def history(folder):
    tools = [{} for _ in range(8)]
    for name, seal in HISTORY.items():
        path = folder / SOURCE / name
        if sha(path) != seal:
            raise ValueError("History changed")
        for row in json.loads(path.read_text())["data"]:
            t, x, k, y = (row[v] for v in ("t", "x", "k", "y"))
            if (x, k) in tools[t] or type(y) != bool:
                raise ValueError("Duplicate key or invalid outcome")
            tools[t][x, k] = y
    if any(len(d) != 12 or len({k[0] for k in d}) != 6 for d in tools):
        raise ValueError("Incomplete pairs")
    return tools


def forecast(records, x):
    if any(v[0] == x for v in records):
        raise ValueError("Target leakage")
    effect = infer(records, x)
    base = posterior(records, x)
    paths = []
    for k in (0, 1):
        joint = base["joint"].T if k else base["joint"]
        conditional = joint[:, 1] / joint.sum(axis=1)
        marginal = (1 + base["scores"][1 - k]) / 2
        paths.append(
            {
                **{key: [effect[key], 1 - effect[key]] for key in EFFECTS},
                "copy": [0.0, 1.0],
                "opposite": [1.0, 0.0],
                "conditional": conditional.tolist(),
                "marginal": [marginal, marginal],
            }
        )
    return {"x": x, "effect": effect, "paths": paths}


def predict(tools):
    out = []
    for d in tools:
        panel = []
        for x in sorted({key[0] for key in d}):
            records = [(a, b, d[a, b]) for a, b in sorted(d) if a != x]
            panel.append(forecast(records, x))
        out.append(panel)
    return {"registration": REG, "history": HISTORY, "predictions": out}


def score(data, tools):
    probabilities = np.empty((len(NAMES), 8, 6, 2))
    truth = np.zeros((8, 6, 2), bool)
    fit = np.zeros((8, 6), bool)
    mass = np.zeros((8, 6))
    for t, panel in enumerate(data["predictions"]):
        for i, r in enumerate(panel):
            x = r["x"]
            fit[t, i] = r["effect"]["fit"]
            mass[t, i] = r["effect"]["support"]
            for k, path in enumerate(r["paths"]):
                observed = tools[t][x, k]
                truth[t, i, k] = tools[t][x, 1 - k]
                probabilities[:, t, i, k] = [
                    path[name][int(observed)] for name in NAMES
                ]
    if (
        not np.isfinite(probabilities).all()
        or probabilities.min() < 0
        or probabilities.max() > 1
    ):
        raise ValueError("Invalid predictions")
    # Round numerical ties only. All conditional tables have finite rational support.
    difference = probabilities - 0.5
    chosen = difference > 1e-14
    correct = chosen == truth[None]
    brier = (probabilities - truth[None].astype(float)) ** 2

    def assess(loss, hit):
        total = loss.sum()
        parts = loss.sum(axis=(1, 2))

        def group(mask):
            return {
                "pairs": int(mask.sum()),
                "hits": int(hit[mask].sum()),
                "brier": float(loss[mask].mean()) if mask.any() else None,
            }

        return {
            "brier": float(loss.mean()),
            "hits": int(hit.sum()),
            "byTool": hit.sum(axis=(1, 2)).tolist(),
            "byDirection": hit.sum(axis=(0, 1)).tolist(),
            "lossByTool": (parts / 12).tolist(),
            "omitted": ((total - parts) / 84).tolist(),
            "exact": group(fit),
            "conflict": group(~fit),
            "credible": group(mass > 0.5),
            "weak": group(mass <= 0.5),
        }

    arms = {name: assess(brier[n], correct[n]) for n, name in enumerate(NAMES)}

    def row(arm):
        return np.array([arm["brier"], *arm["omitted"]])

    gap = np.min([row(arm) for k, arm in arms.items() if k != "mixture"], axis=0) - row(
        arms["mixture"]
    )
    return {
        "registration": REG,
        "arms": arms,
        "crediblePairs": int((mass > 0.5).sum()),
        "fitPairs": int(fit.sum()),
        "posteriorByTool": mass.mean(axis=1).tolist(),
        "minMedianMax": np.quantile(mass, [0, 0.5, 1]).tolist(),
        "effectPairs": int((truth[:, :, 0] != truth[:, :, 1]).sum()),
        "lossAdvantage": gap.tolist(),
        "screen": bool(gap.min() > 1e-14),
    }


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    tools = history(folder.parent)
    data = predict(tools)
    if sys.argv[1] == "score":
        p = folder / "forecasts.json"
        if sha(p) != sys.argv[3] or json.loads(p.read_text()) != data:
            raise ArithmeticError("Decision reconstruction failed")
        data = score(data, tools)
    elif sys.argv[1] != "predict":
        raise ValueError("Unknown stage")
    print(json.dumps(data, allow_nan=False, sort_keys=True, indent=2))
