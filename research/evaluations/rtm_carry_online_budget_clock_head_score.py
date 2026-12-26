"""R4973. Fit two simplex-valued endpoints without learning from the held repeat."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_clock_head as head
import rtm_carry_online_budget_correction_stack as simplex


def estimate(g, keys):
    main = np.array([k.endswith("/all") for k in keys])
    assert main.sum() == 4 and len(main) == 24
    idx = np.arange(4)
    records = {}
    for i, name in enumerate(head.METHODS):
        held = []
        folds = []
        for j in idx:
            train = idx[idx != j]
            x = g[train][:, main, i].mean((0, 1))
            w, opt, gap = simplex.solve(x, tuple(range(9)))
            values = w @ g[j, :, i] @ w
            w0, v0, _ = simplex.solve(x, (0, 4, 8))
            assert opt + 1e-14 >= v0
            if name == "relationOff":
                assert abs(opt - v0) < 1e-14
                assert abs(values - w0 @ g[j, :, i] @ w0).max() < 1e-12
            low = w.reshape(3, 3).sum(1)
            high = w.reshape(3, 3).sum(0)
            independent = np.outer(low, high).ravel()
            assert abs(independent @ head.VERTEX - w @ head.VERTEX).max() < 1e-14
            assert abs(values - independent @ g[j, :, i] @ independent).max() < 1e-14
            folds.append(
                {
                    "train": train.tolist(),
                    "held": int(j),
                    "lowerEnd": low.tolist(),
                    "upperEnd": high.tolist(),
                    "trainGain": opt,
                    "fixedTrainGain": v0,
                    "gap": gap,
                    "rows": values.tolist(),
                }
            )
            held.append(values)
        means = np.mean(held, axis=0)
        records[name] = {
            "crossfit": folds,
            "means": means.tolist(),
            "main": means[main].tolist(),
            "gain": float(means[main].mean()),
            "losses": [
                k
                for k, m in zip(keys, means, strict=True)
                if not k.endswith("/all") and m < 0
            ],
        }
    return records


def test():
    rng = np.random.default_rng(497301)
    largest = 0.0
    for _ in range(16):
        p = rng.uniform(0.1, 0.9, 30)
        delta = rng.random((2, 30)) - p
        y = rng.integers(0, 2, 30)
        z = rng.uniform(-1, 1, (1, 1, 30))
        q = rng.random((1, 30))
        q /= q.sum()
        g, _ = head.moment(delta, y - p, z, q)
        g = g[0, 0, 0]
        w, v, _ = simplex.solve(g, tuple(range(9)))
        low = w.reshape(3, 3).sum(1)
        high = w.reshape(3, 3).sum(0)
        right = (1 + z[0, 0]) / 2
        trial = np.vstack([p, p + delta])
        pred = (1 - right) * (low @ trial) + right * (high @ trial)
        actual = q[0] @ ((y - p) ** 2 - (y - pred) ** 2)
        assert pred.min() >= -1e-14 and pred.max() <= 1 + 1e-14
        largest = max(largest, float(abs(v - actual)))
    assert largest < 1e-14
    return largest


def report(folder):
    parts = []
    files = []
    check = json.loads(
        (head.ROOT / "rtm-autoresearch-4968-duration-checks.json").read_text()
    )
    for i in range(4):
        path = head.path(i, folder)
        with np.load(path) as z:
            assert int(z["run"]) == 4969 + i and str(z["registration"]) == head.REG
            assert str(z["source"]) == check["data"][i]["hash"]
            assert (
                tuple(z["arms"]) == simplex.ARMS
                and tuple(z["methods"]) == head.METHODS
                and tuple(z["actions"]) == head.ACTIONS
            )
            if not i:
                keys = z["keys"].tolist()
            assert keys == z["keys"].tolist()
            assert z["prefix"] < 1e-8 and z["error"] < 1e-14
            parts.append(z["gains"])
            files.append(head.sha(path))
    data = np.stack(parts)
    assert data.shape == (4, 24, 3, 8, 9, 9)
    for j in [2, 6, 7]:
        for a in (1, 2):
            np.testing.assert_allclose(
                data[:, :, a, j], data[:, :, 0, j], rtol=0, atol=1e-14
            )
    assert len(set(keys)) == 24
    results = {key: estimate(data[:, :, a], keys) for a, key in enumerate(simplex.ARMS)}
    return {
        "run": 4973,
        "registration": head.REG,
        "inputs": files,
        "keys": keys,
        "actions": head.ACTIONS,
        "methods": head.METHODS,
        "results": results,
        "toyError": test(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, default=head.ROOT)
    p.add_argument("--check", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    args = p.parse_args()
    print(
        json.dumps(
            test() if args.check else report(args.folder),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
