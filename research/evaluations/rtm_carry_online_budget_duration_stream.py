"""R5349. Does a prior from earlier completed histories predict new evidence?"""

import json

import numpy as np
import rtm_carry_online_budget_duration_reweight as direct
import torch

from research.runtime.rtm_duration_stream import replay

REG = "a61a68eda5763c1493112f6c9910a6012160810c"
NAMES = ("decay", "reset", "persistent", "last", "long", "short")
f, prior = direct.f, direct.prior
REPEATS = 128


def paths(seed):
    rng = np.random.default_rng(seed)
    w = direct.matching.W
    assert w.shape == (9,) and (w > 0).all() and abs(w.sum() - 1) < 1e-14
    draw = rng.choice(9, (8, REPEATS, 32), p=w)
    order = rng.random(draw.shape).argsort(axis=-1)
    draw = np.take_along_axis(draw, order, axis=-1)
    return order, draw


def sequences(x, seed):
    assert x.shape == (2, 8, 32, 9) and np.isfinite(x).all()
    order, draw = paths(seed)
    r = x[:, np.arange(8)[:, None, None], order, draw]
    assert r.shape == (2, 8, REPEATS, 32)
    return r


def simulate(x, seed):
    r = sequences(x, seed)
    q, g = replay(r)
    assert (q[:4, ..., 0] == 0.5).all()
    joint = np.logaddexp(0.0, r.sum(-1)) - np.log(2.0)
    den = np.logaddexp(0.0, r) - np.log(2.0)
    error = float(abs(g[2].sum(-1) + den.sum(-1) - joint).max())
    for cut in (0, 1, 8, 16, 31):
        alt = r.copy()
        alt[..., cut:] = 1 - alt[..., cut:]
        qa, ga = replay(alt)
        np.testing.assert_array_equal(qa[..., : cut + 1], q[..., : cut + 1])
        np.testing.assert_array_equal(ga[..., :cut], g[..., :cut])
    assert error < 1e-10 and (g[1] == 0).all()
    return (
        g[..., 1:].mean((-2, -1)).transpose(1, 2, 0),
        q[..., 1:].mean((-2, -1)).transpose(1, 2, 0),
        error,
    )


def phase(start, hashes, simulator=simulate, names=NAMES):
    series = []
    probabilities = []
    errors = []
    for run in range(start, start + 4):
        source, i = direct.evidence.source(run)
        path = direct.evidence.path(run)
        assert f.pred.sha(path) == hashes[run - start]
        with np.load(source.value.pred.inputs.path(i)) as z:
            assert (z["steps"][:, 5] + 2 <= 63).all()
        with np.load(path) as z:
            assert z["run"] == run and z["source"] == direct.evidence.LOCKS[run - 5332]
            x = z["logRatio"][0, ..., -1].reshape(2, 8, 32, 9)
        g, q, error = simulator(x, run * 100 + 1)
        series.append(g)
        probabilities.append(q)
        errors.append(error)

    def blocks(v):
        return np.stack(v).reshape(4, 2, 2, 4, len(names)).transpose(2, 0, 3, 1, 4)

    values = blocks(series)
    avg, se, ok, c = prior.simultaneous(values[..., :1] - values[..., 1:])
    assert avg.size == 4 * (len(names) - 1)
    results = {}
    for e, env in enumerate(direct.risk.ENVS):
        for t, name in enumerate(f.SCHEDULES):
            row = {}
            for j, method in enumerate(names[1:]):
                ix = e, t, j
                a, d = avg[ix], c * se[ix]
                row[method] = [
                    float(a),
                    float(a - d) if ok[ix] else None,
                    float(a + d) if ok[ix] else None,
                ]
            results[env + "/" + name] = row
    return {
        "blocks": values.tolist(),
        "meanPrior": blocks(probabilities).tolist(),
        "results": results,
        "error": max(errors),
        "wins": int((ok & (avg > c * se)).sum()),
        "critical": c,
        "aboveReset": bool(
            (
                ok[..., names[1:].index("reset")]
                & (
                    avg[..., names[1:].index("reset")]
                    > c * se[..., names[1:].index("reset")]
                )
            ).all()
        ),
    }


def report():
    path = f.ROOT / "rtm-autoresearch-5340-duration-reweight.json"
    key = f.pred.sha(path)
    assert key == "1ab2687eae14a15c1dfb2868e9122f84eb347b76c9afd1903d8bf4b13f18ba73"
    hashes = {
        k: v["hashes"]
        for k, v in json.loads(path.read_text()).items()
        if k in ("train", "test")
    }
    train = phase(5332, hashes["train"])
    test = phase(5336, hashes["test"])
    return {
        "run": 5349,
        "registration": REG,
        "hashes": hashes,
        "reference": key,
        "methods": NAMES,
        "repeats": REPEATS,
        "seeds": prior.partial.SEEDS,
        "draws": prior.partial.DRAWS,
        "pathMass": direct.matching.W.tolist(),
        "test": test,
        "train": train,
        "exploratory": True,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
