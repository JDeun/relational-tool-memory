"""R5003. Project adaptive predictions onto constant updates, without fitting to labels."""

import argparse
import itertools
import json

import numpy as np
import rtm_carry_online_budget_anchor_read as anchor

t = anchor.t
REG = "7c79cbb6bc12967306c5acb6df78ff52a31f163a"
FIT = "c20f74018447a8ef33d2b544d73b7854d988cc8c7b9eb1202d5bccdbb7bcf966"
MAP = np.tile(np.eye(2), (4, 1))
VERTICES = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
EPS = 1e-14


def project(gram, w):
    assert gram.shape == (8, 8) and np.linalg.eigvalsh(gram).min() > -EPS
    h = MAP.T @ gram @ MAP
    l = MAP.T @ gram @ w
    candidates = list(VERTICES)
    for u, v in itertools.combinations(VERTICES, 2):
        d = v - u
        q = d @ h @ d
        if q > 0:
            x = np.clip((l - h @ u) @ d / q, 0, 1)
            candidates.append(u + x * d)
    try:
        x = np.linalg.solve(h, l)
        if x.min() >= 0 and x.sum() <= 1:
            candidates.append(x)
    except np.linalg.LinAlgError:
        pass

    def objective(z):
        residual = w - MAP @ z
        return residual @ gram @ residual

    best = min(candidates, key=objective)
    gap = float(2 * max((VERTICES - best) @ (l - h @ best)))
    assert gap < EPS and best.min() >= 0 and best.sum() <= 1 + EPS
    return MAP @ best, gap


def imitate(c, w, train, main):
    # c only contains products of prediction changes, without outcome residuals.
    gram = c[train][:, :, main, :, :].mean((0, 2))
    assert gram.shape == (4, 8, 8) and not w[::2].any()
    fitted = np.zeros_like(w)
    gap = 0.0
    for branch in (1, 3):
        # Handle exact constants directly, including unidentified directions.
        if np.array_equal(w[branch], MAP @ w[branch, :2]):
            fitted[branch] = w[branch]
        else:
            fitted[branch], e = project(gram[branch], w[branch])
            gap = max(gap, e)
    assert not fitted[::2].any()
    return fitted, gap


def test():
    rng = np.random.default_rng(500301)
    for rank in (0, 1, 2, 8):
        for _ in range(8):
            a = rng.normal(size=(rank, 8)) * 0.02
            w = rng.dirichlet(np.ones(3), 4)[:, 1:].ravel()
            z, _ = project(a.T @ a, w)
            assert np.array_equal(z, MAP @ z[:2])
            approx = rng.dirichlet(np.ones(3), 1024)[:, 1:] @ MAP.T
            assert (
                np.linalg.norm(a @ (w - z)) ** 2
                <= np.sum(((approx - w) @ a.T) ** 2, axis=1).min() + EPS
            )
    c = rng.random((4, 4, 24, 8, 8))
    c = c.swapaxes(-1, -2) @ c * 0.0001
    w = np.zeros((4, 8))
    w[1::2] = np.arange(8) / 20
    main = np.arange(24) < 4
    u, _ = imitate(c, w, [0, 1, 3], main)
    c[:, :, 4:] = 0
    c[2] = 0
    v, _ = imitate(c, w, [0, 1, 3], main)
    np.testing.assert_array_equal(u, v)
    return True


def fit():
    parent = t.load("4990-later-game.json")
    p = t.path("5002-anchor-fit.json")
    assert t.sha(p) == FIT
    records = json.loads(p.read_text())
    keys = parent["keys"]
    main = np.array([k.endswith("/all") for k in keys])
    _, c, hashes = t.read_panels(t.ROOT, parent, False, keys)
    assert hashes == records["inputs"]
    data = {}
    error = 0.0
    for a, arm in enumerate(t.ARMS):
        data[arm] = {}
        for r, mode in enumerate(t.MODES):
            data[arm][mode] = {}
            for j, name in enumerate(t.METHODS):
                folds = []
                for k, rec in enumerate(records["results"][arm][mode][name]):
                    train = [n for n in range(4) if n != k]
                    assert train == rec["train"]
                    w = np.array(rec["weights"])
                    z, gap = imitate(c[:, r, :, :, a, j], w, train, main)
                    error = max(error, gap)
                    if name == "relationOff":
                        np.testing.assert_array_equal(z, w)
                    folds.append(
                        {
                            "train": train,
                            "source": rec["weights"],
                            "constant": z.tolist(),
                            "gap": gap,
                        }
                    )
                data[arm][mode][name] = folds
    return {
        "run": 5003,
        "registration": REG,
        "source": FIT,
        "keys": keys,
        "results": data,
        "maxGap": error,
    }


def report(training, held):
    keys = training["keys"]
    main = np.array([k.endswith("/all") for k in keys])
    b, c, ref = t.read_panels(t.ROOT, t.load("4990-later-game.json"), held, keys)
    score = json.loads(t.path("5002-anchor-score.json").read_text())
    expected = score["transfer" if held else "development"]
    data = {}
    peak = 0.0
    for a, arm in enumerate(t.ARMS):
        data[arm] = {}
        for i, mode in enumerate(t.MODES):
            saved = expected[arm][mode]["methods"]
            baseline = np.array(saved["relationOff"]["means"])
            methods = {}
            for j, name in enumerate(t.METHODS):
                rows = []
                for k in range(4):
                    rec = training["results"][arm][mode][name][4 if held else k]
                    assert held or k not in rec["train"]
                    w = np.array(rec["source"])
                    z = np.array(rec["constant"])
                    x, y = b[k, i, :, :, a, j], c[k, i, :, :, a, j]
                    original = anchor.gain(x, y, w)
                    constant = anchor.gain(x, y, z)
                    mse = np.einsum("gi,gkij,gj->k", w - z, y, w - z)
                    assert mse.min() > -EPS
                    rows.append([original, constant, mse])
                orig, mimic, mse = np.mean(rows, 0)
                per = orig - mimic
                common = mimic - baseline
                peak = max(
                    peak,
                    float(abs(orig - saved[name]["means"]).max()),
                    float(abs(common + per - (orig - baseline)).max()),
                )
                if name == "relationOff":
                    assert not mse.any() and not per.any()
                methods[name] = {
                    "original": orig.tolist(),
                    "fixed": mimic.tolist(),
                    "mse": mse.tolist(),
                    "meanError": float(mse[main].mean()),
                    "historyGain": float(per[main].mean()),
                    "fixedGain": float(common[main].mean()),
                    "total": float((orig - baseline)[main].mean()),
                    "wins": int((per[main] > EPS).sum()),
                    "lost": int((orig[~main] < -EPS).sum()),
                }
            item = methods["internal"]
            controls = np.array(
                [
                    item["fixed"],
                    baseline,
                    methods["direct"]["original"],
                    methods["linearized"]["original"],
                ]
            )
            wins = (np.array(item["original"])[main] > controls[:, main] + EPS).all(0)
            data[arm][mode] = {
                "methods": methods,
                "jointWins": int(wins.sum()),
                "pass": bool(wins.all() and item["lost"] == 0),
            }
    assert peak < EPS
    return {"source": ref, "maxError": peak, "results": data}


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--fit", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    assert test()
    fitted = fit()
    if p.parse_args().fit:
        out = fitted
    else:
        out = {
            "registration": REG,
            "run": 5003,
            "source": FIT,
            "keys": fitted["keys"],
            "development": report(fitted, False),
            "transfer": report(fitted, True),
        }
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
