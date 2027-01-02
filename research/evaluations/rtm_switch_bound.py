"""Post hoc residual error floors. No selection or rescoring of test decisions."""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_switch_space import align, replace
from rtm_switch_trial import encode, scenarios, texts


def paired(h, kind, axis):
    if kind not in ("same", "cross") or axis not in (0, 1):
        raise ValueError("expected intervention, not placebo")
    mapping = {
        (4 * g + s, 4 * j + d): 4 * g + a
        for k, g, s, c, j, d, a in scenarios(len(h) // 4)
        if k == kind and c == axis
    }
    assert len(mapping) == len(h)
    pairs = []
    for (source, other), goal in mapping.items():
        assert source != other and (other, source) in mapping
        if source < other:
            pairs.append([source, other, goal, mapping[other, source]])
    idx = np.asarray(pairs).T
    assert sorted(idx[:2].ravel()) == sorted(idx[2:].ravel()) == list(range(len(h)))
    return h[idx]


def norm2(x):
    return float(np.square(x).sum())


def lower_bound(pairs, u):
    x, y, a, b = pairs
    # Pairs are undirected here. Each contributes both directed errors.
    base = norm2(x - a) + norm2(y - b)
    if not base > 0:
        raise ValueError("undefined normalization")
    floor = norm2(x + y - a - b) / 2
    lengths = np.linalg.norm(y - x, axis=1) - np.linalg.norm(b - a, axis=1)
    individual = floor + norm2(lengths) / 2
    # The optimizer only needs the span of differences between the states.
    d = np.concatenate((y - x, x - y))
    t = np.concatenate((a - x, b - y))
    _, s, v = np.linalg.svd(np.concatenate((d, t)), full_matrices=False)
    q = v[s > s.max() * 1e-11].T
    db, tb = d @ q, t @ q
    z = tb.T @ db
    vals, vecs = np.linalg.eigh(z + z.T - db.T @ db)
    chosen = vals > base * 1e-12
    basis = q @ vecs[:, chosen]
    best = norm2((d @ basis) @ basis.T - t)
    assert np.isclose(best, base - vals[vals > 0].sum(), rtol=1e-9, atol=base * 1e-10)
    trial = norm2(replace(x, y, u) - a) + norm2(replace(y, x, u) - b)
    assert np.min(np.diff([0.0, floor, individual, best, trial])) >= -1e-9 * base
    return {
        "base": base,
        "anti": floor / base,
        "pair": individual / base,
        "shared": best / base,
        "positive_rank": int(chosen.sum()),
        "training_rank1": trial / base,
    }


def report(protocol, trial, tag):
    assert __debug__ and tag == trial["tag"]
    histories = [r for panel in ("train", "A", "B") for r in texts(protocol[panel])]
    h, layer, meta = encode(tag, histories)
    del layer
    assert meta == trial["meta"]
    u, _ = align(h[:24].reshape(6, 4, -1))
    output = {}
    for key, start in (("A", 24), ("B", 40)):
        output[key] = {}
        for kind in ("same", "cross"):
            scores = []
            for axis in (0, 1):
                data = paired(h[start : start + 16], kind, axis)
                r = lower_bound(data, u[axis])
                ref = trial["panels"][key]["checks"]["sum_squared"][kind][axis]
                np.testing.assert_allclose(
                    [r["base"], r["training_rank1"] * r["base"]], ref[:2], rtol=1e-10
                )
                scores.append(r)
            output[key][kind] = scores
    return {"tag": tag, "bounds": output}


if __name__ == "__main__":
    args = sys.argv[1:]
    if not __debug__ or len(args) != 3:
        raise ValueError("expected protocol, trial, tag and verification")
    data = report(
        json.loads(Path(args[0]).read_bytes()),
        json.loads(Path(args[1]).read_bytes()),
        args[2],
    )
    print(json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")))
