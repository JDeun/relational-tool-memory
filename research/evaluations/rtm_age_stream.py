"""R1147–48. Carry occurrence evidence across complete, disjoint episodes."""

import argparse
import hashlib

import numpy as np
import rtm_age_rate_ceiling as curve
import torch

test = curve.test
METHODS = ("forget", "pool", "clear", "fixed")
LAYOUTS = ("blocked", "separate", "shuffled")
NODES, WEIGHTS = np.polynomial.legendre.leggauss(65)
NODES = (1 + NODES) / 2
WEIGHTS = WEIGHTS / 2


def archive(model):
    name = model or "direct"
    return test.root / f"rtm-autoresearch-1148-{name}-plans.json.gz"


def rates(bf, reset, split=False):
    assert (
        bf.ndim == 1 and 1 <= len(bf) <= 128 and np.isfinite(bf).all() and bf.min() >= 0
    )
    assert 0 <= reset <= 1
    w = WEIGHTS.copy()
    result = np.zeros(len(bf))
    for i, z in enumerate(bf):
        if split and i == 64:
            w = WEIGHTS.copy()
        result[i] = w @ NODES
        w *= (1 - NODES) + NODES * z
        w = (1 - reset) * (w / w.sum()) + reset * WEIGHTS
    assert result.min() > 0 and result.max() < 1
    return result


def design(evidence, high, seed):
    assert evidence.shape == (192,)
    rng = np.random.default_rng(seed)
    take = np.r_[2 * np.arange(64) + rng.integers(0, 2, 64), 128:192]
    blocks = [rng.permutation(64), rng.permutation(64) + 64]
    order = np.concatenate(blocks[::-1] if seed % 2 else blocks)
    orders = {"blocked": order, "separate": order, "shuffled": rng.permutation(128)}
    rows = {}
    for name, idx in orders.items():
        selected = evidence[take[idx]]
        p = {
            "pool": rates(selected, 0, name == "separate"),
            "forget": rates(selected, 1 / 16, name == "separate"),
            "fixed": np.full(128, high),
            "clear": np.full(128, 0.5),
        }
        inv = idx.argsort()
        rows[name] = {
            "order": idx.tolist(),
            "rates": {k: v[inv].tolist() for k, v in p.items()},
        }
    return {"seed": seed, "take": take.tolist(), "layouts": rows}


def expand(r):
    r = np.asarray(r)
    assert r.shape == (32, 128)
    v = np.concatenate((r[:, :64].repeat(2, 1), r[:, 64:]), axis=1)
    return v.repeat(64, axis=1)


def source(model):
    held = test.b.fresh.read(test.data.PATH)
    assert set(held["held"]) == {"x"} and test.digest(held) == test.direct.SOURCE
    x = np.asarray(held["held"]["x"])
    assert x.shape == (192, 64, 16)
    h = x[0, -1, 2:8].sum() * 2
    off = np.zeros(12288)
    a, b, _, _ = curve.endpoints(x, off, h)
    bf = (b / a).reshape(192, 64)
    p = 2 * x[:, :, 8:10].sum(-1)
    f = 2 * x[0, :, 2:8].sum(-1)
    np.testing.assert_allclose(
        bf, curve.trial.old.alarm.ratio(p, f), rtol=1e-10, atol=1e-10
    )
    if model:
        proof, meta = test.prior.load_model(model)
        signals = {model: proof["residual"]}
        key = meta["sha256"]
    else:
        ref = test.b.fresh.read(test.direct.PATH)
        key = test.digest(ref)
        assert key == test.prior.trial.FROZEN
        signals = {k: np.asarray(v["s"]) for k, v in ref["outputs"].items()} | {
            "off": off
        }
    return (
        key,
        bf[:, -1],
        float(h),
        {k: curve.endpoints(x, s, h) for k, s in signals.items()},
    )


def forecasts(params, plans):
    for layout in LAYOUTS:
        for method in METHODS:
            t = expand([p["layouts"][layout]["rates"][method] for p in plans])
            for name, z in params.items():
                p = curve.value(z, t)
                assert p.shape == (32, 12288) and p.min() >= 0 and p.max() <= 1
                yield layout, method, name, p


def sha(p):
    return hashlib.sha256(p.astype("<f8").tobytes()).hexdigest()


def prepare(model):
    key, bf, h, params = source(model)
    plans = [design(bf, h, seed) for seed in range(114800, 114832)]
    hashes = {f"{a}/{b}/{c}": sha(p) for a, b, c, p in forecasts(params, plans)}
    return {
        "run": 1148,
        "inputs": test.direct.SOURCE,
        "source": key,
        "model": model,
        "high": h,
        "evidence": bf.tolist(),
        "plans": plans,
        "hashes": hashes,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    model = parser.parse_args().model
    path = archive(model)
    assert not path.exists()
    row = prepare(model)
    test.b.fresh.write(path, row)
    print(model, test.digest(row), len(row["hashes"]))
