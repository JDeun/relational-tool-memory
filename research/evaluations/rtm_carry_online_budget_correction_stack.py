"""R4960. Cross-fit direct mixtures with and without an internal trust read."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

REG = "578d0e1ca0db77cc3d6861165b0b449cb37954b9"
SOURCE = "aee8b6996365b6c46490d67c8dbea0725b8984a5b964d8263c076774ddfdf5b1"
METHODS = (
    "first",
    "F",
    "unscaledF",
    "oddsF",
    "direct",
    "mlp",
    "untied",
    "relationOff",
    "linearized",
    "internal",
)
ARMS = ("Qwen4388", "Gemma4388", "Qwen4476")
SHARED = tuple(range(7))
GROUPS = {
    "common": SHARED,
    "off": (*SHARED, 7),
    "linear": (*SHARED, 8),
    "internal": (*SHARED, 9),
    "both": tuple(range(9)),
    "all": tuple(range(10)),
}


def solve(g, indices):
    assert np.isfinite(g).all() and np.array_equal(g, g.T)
    # g is concave on the simplex. Enumerate relative interiors of its faces.
    # Singular stationary faces have equally good solutions on their boundary.
    z = g[np.ix_(indices, indices)]
    tang = z[1:, 1:] - z[1:, :1] - z[:1, 1:] + z[0, 0]
    assert np.linalg.eigvalsh(tang).max(initial=0) < 1e-14
    top = -np.inf
    for k in range(1, len(indices) + 1):
        for subset in itertools.combinations(indices, k):
            j = subset[0]
            w = np.zeros(len(g))
            if k > 1:
                v = np.asarray(subset[1:])
                gram = g[v, j, None] + g[j, v] - g[j, j] - g[np.ix_(v, v)]
                try:
                    x = np.linalg.solve(gram, g[v, j] - g[j, j])
                except np.linalg.LinAlgError:
                    continue
                if x.min() < 0 or x.sum() > 1:
                    continue
                w[v] = x
            w[j] = 1 - w.sum()
            gain = w @ g @ w
            if gain > top:
                top = gain
                best = w
    bound = 2 * ((g @ best)[list(indices)].max() - top)
    assert best.min() >= -1e-15 and abs(best.sum() - 1) < 1e-14
    assert -1e-15 <= bound <= 1e-12
    return best, float(top), float(bound)


def check():
    # Known maximizer on a face, including collinear and duplicated forecasts.
    error = 0
    for count in range(1, 11):
        target = np.zeros(10)
        target[:count] = np.arange(1, count + 1)
        target /= target.sum()
        z = target[:, None] + target - np.eye(10)
        w, g, _ = solve(z, GROUPS["all"])
        error = max(
            error, float(abs(w - target).max()), float(abs(g - target @ target))
        )
    for value in (-1.0, 0.0, 1.0):
        _, g, _ = solve(np.full((10, 10), value), GROUPS["all"])
        assert g == value
    assert error < 1e-12
    return error


def run(data, keys, arm):
    main = np.asarray([k.endswith("/all") for k in keys])
    assert main.sum() == 4 and len(keys) == 24
    totals = data[:, :, arm]
    average = totals[:, main].mean(1)
    models = {}
    for name, idx in GROUPS.items():
        rows = []
        folds = []
        for i in range(5):
            train = np.arange(4) != i
            assert train.sum() == (4 if i == 4 else 3)
            matrix = average[train].mean(0)
            w, g, err = solve(matrix, idx)
            detail = {
                "train": np.flatnonzero(train).tolist(),
                "weights": w.tolist(),
                "objective": g,
                "gap": err,
            }
            if i < 4:
                detail["held"] = i
                values = w @ totals[i] @ w
                rows.append(values)
                detail["rows"] = values.tolist()
            folds.append(detail)
        avg = np.mean(rows, axis=0)
        models[name] = {
            "crossfit": folds[:4],
            "refit": folds[-1],
            "means": avg.tolist(),
            "gain": float(avg[main].mean()),
            "positive": int((avg[main] > 0).sum()),
            "losses": [
                k
                for k, v in zip(keys, avg, strict=True)
                if not k.endswith("/all") and v < 0
            ],
        }

    def gains(m):
        return np.array(models[m]["means"])[main]

    lead = gains("internal") - np.maximum(gains("off"), gains("linear"))
    extra = gains("all") - gains("both")
    return {
        "models": models,
        "lead": lead.tolist(),
        "wins": int((lead > 0).sum()),
        "increment": extra.tolist(),
        "meanIncrement": float(extra.mean()),
    }


def report(folder):
    paths = [folder / f"rtm-autoresearch-{i}-mixture.npz" for i in range(4956, 4960)]
    arrays = []
    audit = []
    for i, path in enumerate(paths):
        with np.load(path) as z:
            assert (
                int(z["run"]) == 4956 + i
                and str(z["registration"]) == REG
                and str(z["source"]) == SOURCE
            )
            assert tuple(z["methods"]) == METHODS and tuple(z["arms"]) == ARMS
            if not i:
                keys = z["panels"].tolist()
            assert keys == z["panels"].tolist()
            arrays.append(z["gains"])
            audit.append(float(z["error"]))
    data = np.stack(arrays)
    assert data.shape == (4, 24, 3, 10, 10) and max(audit) < 1e-14
    return {
        "run": 4960,
        "registration": REG,
        "source": SOURCE,
        "inputs": [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
        "methods": METHODS,
        "groups": GROUPS,
        "keys": keys,
        "check": check(),
        "audit": audit,
        "results": {s: run(data, keys, i) for i, s in enumerate(ARMS)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, default=Path("research/results"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    print(
        json.dumps(
            check() if args.check else report(args.folder),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
