"""R7478. Gate memory by two model-selected names and freeze all reader decisions."""

import numpy as np
import rtm_repair_memobind_data as src
from rtm_repair_apimemo_relation import compare

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7478, "policy")
METHODS = (
    "two questions",
    "off",
    "always",
    "previous",
    "cosine",
    "prewrite",
    "external",
    "role",
    "role both orders",
    "known mapping",
    "known source",
    "cosine with slip copy",
    "wrong past",
    "ignore past",
    "individual",
    "shared",
)
EPS = 1e-12


def gap(x):
    if x.shape[-2:] != (2, 2) or not np.isfinite(x).all():
        raise ValueError("Invalid two-display logits")
    a = x.astype(float)
    delta = a[..., 0] - a[..., 1]
    return delta[..., 0] - delta[..., 1]


def choose(a):
    return np.where(abs(a) <= EPS, 0, np.sign(a)).astype(np.int8)


def questions(r):
    name, function, role = [gap(r[k]) for k in ("name", "function", "role")]
    if (
        name.shape != (32, 2, 2)
        or function.shape != name.shape
        or role.shape != (32, 2, 2, 2, 2)
    ):
        raise ValueError("Changed source probe layout")
    # Primary gate receives only forecasts in the common alias list.
    selected = name[:, :, None, :] < -EPS
    called = function[:, :, :, None] < -EPS
    marginal = role[..., 0] > EPS
    joint = role.sum(-1) > EPS
    m = np.arange(2)[:, None]
    oracle = np.broadcast_to(m == np.arange(2), joint.shape)
    return (
        np.stack([selected == called, marginal, joint, selected == m, oracle], -1),
        name,
        function,
        role,
    )


def fixed(runs):
    if runs.shape != (32, 3, 3):
        raise ValueError("Expected 32 triples")
    out = np.empty((32, 2))
    for i, ((a, x, y), (b, j, k), (q, u, v)) in enumerate(runs):
        for w in (0, 1):
            out[i, w] = compare(a, (x, y)[w], b, (j, k)[w], q, u, v)[2]
    return out


def read(r, g, cosine):
    x = r["logits"]
    if x.shape != (10, 2, 1024, 2) or not np.array_equal(x[0, 0], x[0, 1]):
        raise ValueError("Invalid or world-dependent baseline")
    a = gap(x.reshape(10, 2, 32, 2, 2, 2, 2, 2, 2))
    choices = choose(a).transpose(2, 3, 4, 5, 6, 1, 0)
    if (
        not np.array_equal(choices[..., 2], choices[..., 9])
        or np.max(abs(x[2] - x[9])) > 1e-5
    ):
        raise ValueError("Inexact restoration")
    off, _, joint, *_ = np.moveaxis(choices, -1, 0)
    fixed_vote = choose(cosine)[:, None, None, None, None, :]
    use = g[..., 0, None, None]
    copy = np.array([1, -1], np.int8)[:, None]
    votes = [np.where(use, joint, off), off, joint]
    for pick in (choices[..., 1], fixed_vote, choices[..., 4], choices[..., 3]):
        votes.append(np.where(use, pick, off))
    for gate in range(1, 5):
        votes.append(np.where(g[..., gate, None, None], joint, off))
    votes.append(np.broadcast_to(np.where(use, fixed_vote, copy), off.shape))
    for j in (7, 8, 5, 6):
        votes.append(np.where(use, choices[..., j], off))
    return np.stack(votes, axis=-1), choices


def policy(d, raw):
    if (
        len(raw) != 2
        or not np.array_equal(d["display"], src.ROWS)
        or not np.array_equal(d["styles"], np.arange(32) % 16)
    ):
        raise ValueError("Unexpected source assignments")
    cos = fixed(d["runs"])
    out = []
    for r in raw:
        if (
            not np.array_equal(r["counts"], [384, 1024, 256, 256, 1024])
            or r["parameters"][0] != r["parameters"][1]
            or any(r[k].max() > 0.003 for k in ("replayError", "trainError"))
            or not all(np.isfinite(x).all() for x in r.values())
        ):
            raise ValueError("Divergent capture")
        g, name, func, role = questions(r)
        votes, choices = read(r, g, cos)
        tokens = np.add.reduceat(r["tokens"], np.cumsum(np.r_[0, r["counts"][:-1]]))
        out.append([g, name, func, role, votes, choices, tokens])
    keys = ("gates", "requested", "function", "role", "votes", "choices", "tokens")
    return {
        "methods": np.asarray(METHODS),
        "fixed": cos,
        **{k: np.stack(a) for k, a in zip(keys, zip(*out, strict=True), strict=True)},
    }


def report():
    d = io.load(src.DEST, PINS[7475])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7476)]
    return {
        "run": 7478,
        "registration": REG,
        "sources": [PINS[i] for i in (7475, 7476, 7477)],
        "layout": "Primary answers from equality of requested and function alias predictions. Votes axes model, item, language, function tag, requested tag, slip index, world, reader. Gates do not observe slip or world.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
