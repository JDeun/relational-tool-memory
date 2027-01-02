"""R6997. Learn the message channel without seeing either test tool or its answers."""

import numpy as np
import rtm_repair_glasspair_policy as before

io, PINS = before.io, before.PINS
prior = before.prior
REG = "660153f5980e251f12b1ab24e0d1d547ad0c4c7b"
METHODS = (
    *prior.src.METHODS,
    *(
        kind + "_" + m
        for kind in ("soft", "hard", "softNoD", "hardNoD")
        for m in before.MODES
    ),
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-glassfit-{label}.json"


DEST = file(6997, "policy")


def split(pair):
    if (
        pair.shape != (64, 2)
        or (pair[:, 0] == pair[:, 1]).any()
        or not np.isin(pair, np.arange(8)).all()
    ):
        raise ValueError("Invalid candidates")
    mask = (pair[:, None, :, None] != pair[None, :, None, :]).all((2, 3))
    if (mask.sum(1) == 0).any() or mask.diagonal().any():
        raise ValueError("Missing disjoint tools")
    return mask


def fit(x, y):
    if not np.isfinite(x).all() or x.ndim != 2 or len(y) != len(x):
        raise ValueError("Invalid training rows")
    rms = np.sqrt((x * x).mean(0))
    if not (rms > 0).all():
        raise ValueError("No power in a channel")
    std = x / rms
    gram = std.T @ std / len(x)
    return (
        np.linalg.solve(gram + 0.01 * np.eye(x.shape[1]), std.T @ y / len(x))
        / rms[:, None]
    )


def decode(m, mask):
    if m.shape != (2, 3, 1024, 2) or mask.shape != (64, 64) or mask.dtype.kind != "b":
        raise ValueError("Expected two paired captures and a training mask")
    d, u, z = prior.read.layer.rows(64).T
    y = np.column_stack([u, u * z]).astype(float)
    weights = np.zeros((2, 2, 3, 64, 3, 2))
    pred = np.empty((2, 2, 3, 1024, 2))
    groups, inverse = np.unique(mask, axis=0, return_inverse=True)
    for b, mode in np.ndindex(2, 3):
        design = np.column_stack([m[b, mode], d]).astype(float)
        for group, allowed in enumerate(groups):
            train = np.repeat(allowed, 16)
            ids = inverse.ravel() == group
            take = np.repeat(ids, 16)
            for j, w in enumerate((3, 2)):
                coef = fit(design[train, :w], y[train])
                weights[b, j, mode, ids, :w] = coef
                pred[b, j, mode, take] = design[take, :w] @ coef
    return weights, pred


def soft(x, role, d, h):
    # Expanding the four probabilities with U=E[u], V=E[u*z]
    # gives E[p] and E[p*u] without an explicit label loop.
    u, v = x[..., 0], x[..., 1]
    p0 = 0.5 + 0.15 * h
    ep = p0 - 0.35 * h * u * v
    epu = p0 * u - 0.35 * h * v
    return 0.5 * u + (49 * d * role * ep - 31 * epu) / 60


def messages(pred, h):
    x = pred[:, :, :, np.arange(1024) ^ int(h < 0)].clip(-1, 1)
    if h < 0:
        x[..., 1] *= -1
    return np.concatenate(
        [x[:, 0], np.sign(x[:, 0]), x[:, 1], np.sign(x[:, 1])], axis=1
    )


def forecast(pred, base):
    idx = prior.read.base.unpack(np.arange(1024)).astype(int)
    d = prior.read.layer.rows(64)[:, 0][idx]
    votes = []
    for j, h in enumerate(base["grid"]):
        role = np.tile(base["role"][:, :3, j], (1, 4, 1, 1, 1, 1, 1))
        x = messages(pred, h)[:, :, idx]
        values = soft(x, role, d, h)
        for k in (slice(3, 6), slice(9, 12)):
            values[:, k] = prior.old.judge(x[:, k], role[:, k], d, h)
        votes.append(prior.read.vote(values))
    return np.concatenate([base["choice"], np.stack(votes, axis=2)], axis=1)


def report():
    data = io.load(prior.src.DEST, PINS[6988])
    base = io.load(prior.DEST, PINS[6991])
    m = io.load(before.DEST, PINS[6994])["parts"][:, :, 0]
    mask = split(data["pair"])
    weights, pred = decode(m, mask)
    choice = forecast(pred, base)
    return {
        "run": 6997,
        "registration": REG,
        "sources": [PINS[n] for n in (6988, 6991, 6994)],
        "methods": METHODS,
        "layout": "Mask indexed by test and training ticket. Weights in raw coordinates by model, features with/without d, mode, ticket, three inputs and two signs. Pred before clipping in flat order. First 15 votes from R6991, then blocks of 3 soft, hard, soft w/o d, hard w/o d.",
    }, {
        "mask": mask,
        "weights": weights,
        "pred": pred,
        "grid": base["grid"],
        "choice": choice,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
