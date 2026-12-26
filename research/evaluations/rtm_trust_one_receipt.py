"""R1464. Freeze which provenance bit to request, when, and both possible continuations."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_coupled_fit as fit
import torch

b, digest, trial = fit.b, fit.digest, fit.four.trial
PATH = trial.root / "rtm-autoresearch-1464-choice.json.gz"
LOCK = "b0c684df6974417d3b6f13e2bc9f160d50a179df341a0eeb2b9c514ae8ab14d2"
PRIMARY = fit.PRIMARY
KINDS = (
    PRIMARY,
    "pair_permuted",
    "pair_tangent",
    "pair_episode",
    "pair_relation",
    "pair_linear",
    "pair_tanh",
    "pair_bilinear",
)
LIMIT = 0.005
FIXED = (0, 1, 3, 7, 15, 31, 63)
OTHER = (0.0, 0.0005, 0.001, 0.002, 0.01, 0.02, 0.05)


def split(w, p):
    assert w.shape == p.shape and w.shape[-1] == 4
    assert np.isfinite(w).all() and w.min() >= 0 and p.min() >= 0 and p.max() <= 1
    np.testing.assert_allclose(w.sum(-1), 1.0, atol=1e-12, rtol=0)
    sides = []
    values = []
    base = (w * p).sum(-1)
    for k in (1, 2):
        on, off = [k, 3], [0, 3 - k]
        r = w[..., on].sum(-1)
        u = w[..., off].sum(-1)
        assert np.minimum(r, u).min() > 0
        a = (w[..., on] * p[..., on]).sum(-1) / r
        c = (w[..., off] * p[..., off]).sum(-1) / u
        val = r * u * (a - c) ** 2
        np.testing.assert_allclose(
            r * (a - base) ** 2 + u * (c - base) ** 2, val, rtol=0, atol=1e-14
        )
        sides.append(np.stack((c, a), -1))
        values.append(val)
    return base, np.stack(sides, -2), np.stack(values, -1)


def choose(values, limit=LIMIT, at=None, side=None):
    n, t, k = values.shape
    assert k == 2 and np.isfinite(values).all() and values.min() >= 0
    assert (at is None and side is None) or (
        at is not None and 0 <= at < t and side in (None, 0, 1)
    )
    picks = []
    for seq in values:
        for i, v in enumerate(seq):
            if i == at if at is not None else max(v) >= limit or i == t - 1:
                picks.append((i, int(v[1] > v[0]) if side is None else side))
                break
    assert len(picks) == n
    return np.asarray(picks)


def paths(base, sides, actions):
    n, t = base.shape
    assert sides.shape == (n, t, 2, 2) and actions.shape == (n, 2)
    assert np.issubdtype(actions.dtype, np.integer)
    i, j = actions.T
    assert i.min() >= 0 and i.max() < t and j.min() >= 0 and j.max() <= 1
    return np.where(
        (np.arange(t)[None, :] >= i[:, None])[..., None],
        sides[np.arange(n), :, j, :],
        base[..., None],
    )


def freeze(values, base, sides):
    assert set(values) == set(KINDS) | {"off"}
    policies = {k: choose(v) for k, v in values.items()}
    v = values["off"]
    policies.update({f"threshold_{q:g}": choose(v, q) for q in OTHER})
    policies.update({f"fixed_{i}": choose(v, at=i) for i in FIXED})
    policies.update(
        {k: choose(v, at=0, side=j) for j, k in enumerate(("always_a", "always_b"))}
    )
    assert len(policies) == 25
    # The common conditional table and the action determine both outcomes.
    return {
        k: {"actions": a.tolist(), "branches": digest(paths(base, sides, a).tolist())}
        for k, a in policies.items()
    }


def controls(doc, w, p, signals):
    base, sides, direct = split(w, p)
    values = {"off": direct}
    for name, s in signals.items():
        mass = fit.update(torch.tensor(w), torch.tensor(s)).numpy()
        forecast, _, values[name] = split(mass, p)
        np.testing.assert_allclose(
            forecast.ravel(), doc["predictions"][name], atol=1e-6, rtol=0
        )
    return values, base, sides


@torch.no_grad()
def signals(net, cache, x, doc):
    out = {}
    times = {}
    main = doc["learned"][PRIMARY]["matrix"]
    for key in KINDS:
        mat = torch.tensor(doc["learned"][key]["matrix"] if key in fit.READ else main)
        start = perf_counter()
        s = torch.cat(
            [
                fit.read(net, cache, x, idx, mat, (fit.READ | fit.ABLATE)[key])
                for idx in torch.arange(len(x) // 2).split(128)
            ]
        )
        times[key] = perf_counter() - start
        print(key, times[key], flush=True)
        out[key] = s.double().reshape(256, 64, 2).tolist()
    np.testing.assert_allclose(
        np.asarray(out[PRIMARY]).reshape(-1, 2), doc["signals"], atol=1e-8, rtol=0
    )
    return out, times


def run(checkpoint):
    doc = b.fresh.read(fit.PATH)
    assert digest(doc) == LOCK
    _, (x, w, p), _ = fit.inputs()
    net = fit.query.write.Query(checkpoint)
    cache, prep = fit.query.prepare(net, x)
    rows, times = signals(net, cache, x, doc)
    start = perf_counter()
    values, base, sides = controls(
        doc, w.numpy().reshape(256, 64, 4), p.numpy().reshape(256, 64, 4), rows
    )
    policies = freeze(values, base, sides)
    elapsed = perf_counter() - start
    return {
        "run": 1464,
        "signals": rows,
        "policies": policies,
        "primary": PRIMARY,
        "parents": [fit.LOCK, LOCK],
        "reference": prep,
        "seconds": times,
        "selectionAndVerification": elapsed,
        "direct": base.tolist(),
        "conditional": sides.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert not PATH.exists()
    result = run(args.checkpoint)
    b.fresh.write(PATH, result)
    assert result == b.fresh.read(PATH)
    print(digest(result))
