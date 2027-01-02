"""Generate blind configuration services and turn real responses into evidence."""

import numpy as np
from field_bayes import fit as direct_fit
from field_bayes import posterior
from field_memory import external, predict
from field_memory import fit as learned_fit
from field_parser import Service

SEEDS = {"a": 486101001, "b": 486201001}
SIZES = ((3, 6), (6, 18))
METHODS = (
    "mixed",
    "single",
    "recent",
    "reference",
    "inside",
    "external",
    "off",
    "reverse",
    "refit",
    "late",
)


def switch(rng, prev, changed, w):
    return (prev + changed * rng.integers(1, w, prev.shape)) % w


def train(seed):
    rng = np.random.default_rng(seed)
    b, w = 16384, 6
    cls = rng.integers(0, 2, b)
    prev = rng.integers(w, size=b)
    change = rng.random(b) < np.choose(cls, [0.15, 0.60])
    truth = switch(rng, prev, change, w)
    inputs = rng.integers(2, size=(b, 10, w))
    origin = np.where(np.arange(10) < 8, prev[:, None], truth[:, None])
    seen = inputs[np.arange(b)[:, None], np.arange(10), origin]
    seen ^= rng.random((b, 10)) < np.choose(cls, [0.05, 0.27])[:, None]
    group = rng.random((b, w)).argsort(axis=1) // 3
    keep = group == group[np.arange(b), truth, None]
    match = inputs == seen[..., None]
    a, z = match[:, :8], match[:, 8:]
    states = {
        m: learned_fit(a, z, keep, truth, seed + 1, m)
        for m in ("inside", "late", "refit")
    }
    states.update(
        {m: direct_fit(a, z, truth, m == "mixed").tolist() for m in ("mixed", "single")}
    )
    states["reference"] = [[0.5, 0.03, 0.4], [0.5, 0.31, 0.4]]
    return states


def scores(data, states, method):
    a, z, k = data
    if method in ("mixed", "single", "reference"):
        return posterior(a, z, k, states[method])
    if method == "recent":
        mass = np.power(0.17, 2 - z.sum(1)) * np.power(0.83, z.sum(1)) * k
        return mass / mass.sum(1, keepdims=True)
    if method == "external":
        return external(a, z, k, states["inside"], "inside")
    return predict(
        a, z, k, states[method if method in ("refit", "late") else "inside"], method
    )


def labs(seed, size, n=256):
    l, w = SIZES[size]
    assert n % 4 == 0
    rng = np.random.default_rng(seed + 2 + size)
    for idx, kind in enumerate(rng.permutation(np.arange(n) % 4)):
        target = int(rng.integers(w))
        noisy = rng.integers(0, 2, (l, w))
        change = rng.random((l, w)) < 0.40
        noisy[-1, target] = kind // 2
        change[-1, target] = kind % 2
        prev = rng.integers(w, size=(l, w))
        cur = switch(rng, prev, change, w)
        name_id = rng.permutation((l + 1) * w)
        names = np.array([f"f{seed}_{size}_{idx}_{i}" for i in name_id]).reshape(
            l + 1, w
        )
        old, live = Service(prev, names), Service(cur, names)
        X = rng.integers(2, size=(l, 10, w))
        y = np.empty_like(X)
        clean = np.empty((l, w), int)
        groups = rng.random((l, w)).argsort(axis=1) // 3
        ids = np.zeros((l, w), int)
        for i in range(l):
            for t, bits in enumerate(X[i]):
                y[i, t] = (old if t < 8 else live).calibrate(i + 1, bits)
            clean[i] = y[i, 8]
            for bit in range((w // 3 - 1).bit_length()):
                ids[i] |= live.calibrate(i + 1, groups[i] >> bit & 1) << bit
        y ^= rng.random(X.shape) < np.choose(noisy, [0.03, 0.31])[:, None, :]
        roots = rng.integers(2, size=(2, w))
        price = float(rng.choice([0.04, 0.12, 0.30, 0.70]))
        public = {
            "x": X,
            "y": y,
            "groups": groups,
            "ids": ids,
            "bits": roots,
            "target": target,
            "cost": price,
        }
        hidden = {
            "prev": prev,
            "cur": cur,
            "noisy": noisy,
            "names": name_id,
            "kind": int(kind),
        }
        yield public, hidden, live, clean


def encode(public):
    x, y, groups, ids, bits = (
        np.asarray(public[k]) for k in ("x", "y", "groups", "ids", "bits")
    )
    l, _, w = x.shape
    same = (x[:, None, :, :] == y.transpose(0, 2, 1)[..., None]).reshape(l * w, 10, w)
    keep = (groups[:, None, :] == ids[..., None]).reshape(l * w, w)
    return (same[:, :8], same[:, 8:], keep), np.eye(4)[2 * bits[0] + bits[1]]


def edited(data, i, flip):
    a, z, k = (x[i : i + 1] for x in data)
    z = z.copy()
    if flip:
        z[0, 0] = ~z[0, 0]
    return a, z, k


def audit_key(keep, target):
    w = keep.shape[-1]
    return (len(keep) // w - 2) * w + int(np.flatnonzero(keep[-w + target])[0])
