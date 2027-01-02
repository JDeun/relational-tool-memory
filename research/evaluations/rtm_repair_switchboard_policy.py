"""R6722. Infer connections from receipts. Never read the latent route."""

import itertools

import numpy as np
import rtm_repair_switchboard_data as src

io, PINS = src.io, src.PINS
DEST = src.file(6722, "policy")
TOL = 1e-12
PERMS = np.asarray(list(itertools.permutations(range(4))), dtype=np.int8)
SMALL = np.array([[0, 1, 2, 3], [2, 3, 0, 1], [2, 1, 0, 3], [0, 3, 2, 1]], np.int8)
READERS = ("copy", "independent", "restricted", "joint")
POLICIES = ("passive", "balanced", "information")


def prior(mapping):
    return np.r_[0.85, np.full(len(mapping) - 1, 0.115 / (len(mapping) - 1)), 0.035]


def marginal():
    return np.stack(
        [
            np.r_[np.bincount(row, weights=prior(PERMS)[:-1], minlength=4), 0.035]
            for row in PERMS.T
        ]
    )


def encode(x):
    return x[..., ::2] * 2 + x[..., 1::2]


def choose(x, p, t):
    """All policies evaluate the same alternatives using only their own past."""
    options = np.r_[-1, (np.arange(4) + t) % 4]
    alt = x[..., None, :] ^ (options[:, None] == np.arange(4))
    cell = t % 4
    weights = p[..., :-1] @ np.eye(4)[PERMS[:, cell]]
    q = (weights[..., None, :] * (0.01 + 0.98 * alt)).sum(-1) + 0.5 * p[..., -1:]
    balanced = abs(alt.mean(-1) - 0.5)
    loss = abs(q - 0.5)
    loss[0] = 0
    loss[1] = balanced
    return options[(loss <= loss.min(-1, keepdims=True) + TOL).argmax(-1)].astype(
        np.int8
    )


def best(p):
    return (p >= p.max(-1, keepdims=True) - TOL).argmax(-1).astype(np.int8)


def predict_joint(x, p, mapping):
    modes = encode(x[..., mapping])
    chance = np.stack(
        [
            np.einsum("...m,...ms->...s", p[..., :-1], modes == k) + p[..., -1:] / 4
            for k in range(4)
        ],
        axis=-1,
    )
    return best(chance)


def predict_independent(x, p):
    prob = (p[..., :4] * x[..., None, :]).sum(-1) + p[..., 4] / 2
    a, b = prob[..., ::2], prob[..., 1::2]
    return best(np.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b], -1))


def update(p, base, expected, bit):
    likelihood = np.where(expected == bit[..., None], 0.99, 0.01)
    unscaled = p.copy()
    unscaled[..., :-1] *= likelihood
    unscaled[..., -1] *= 0.5
    return (31 * unscaled / unscaled.sum(-1, keepdims=True) + base) / 32


def update_joint(p, obs, bit, t, mapping):
    return update(p, prior(mapping), obs[..., mapping[:, t % 4]], bit)


def policy(seen, purchase):
    if (
        seen.ndim != 4
        or seen.shape[-1] != 4
        or seen.dtype.kind not in "iu"
        or not np.isin(seen, [0, 1]).all()
    ):
        raise ValueError("Bad prior observations")
    shape = (3, 5, *seen.shape[:-2])
    pre, sub, sep = prior(PERMS), prior(SMALL), marginal()
    p, r, z = [np.broadcast_to(item, (*shape, *item.shape)) for item in (pre, sub, sep)]
    states = []
    codes = []
    flips = []
    replies = []
    receipts = []
    for t in range(seen.shape[-2]):
        x = seen[..., t, :]
        states.append(p)
        codes.append(
            np.stack(
                [
                    np.broadcast_to(encode(x), (*shape, 2)),
                    predict_independent(x, z),
                    predict_joint(x, r, SMALL),
                    predict_joint(x, p, PERMS),
                ],
                axis=1,
            )
        )
        flip = choose(x, p, t)
        bit, raw = purchase(t, flip.copy())
        if bit.shape != shape or not np.isin(bit, [0, 1]).all() or raw.shape != shape:
            raise ValueError("Invalid purchased response")
        flips.append(flip)
        replies.append(bit.copy())
        receipts.append(raw.copy())
        obs = x ^ (flip[..., None] == np.arange(4))
        p = update_joint(p, obs, bit, t, PERMS)
        r = update_joint(r, obs, bit, t, SMALL)
        cell = t % 4
        refreshed = (31 * z + sep) / 32
        refreshed[..., cell, :] = update(z[..., cell, :], sep[cell], obs, bit)
        z = refreshed
    return {
        "state": np.stack(states, -2),
        "codes": np.stack(codes, -2),
        "flip": np.stack(flips, -1),
        "reply": np.stack(replies, -1),
        "raw": np.stack(receipts, -1),
    }


def report():
    w = io.load(src.DEST, PINS[6721])
    v = policy(w["seen"], src.receipt.observer(w, w["book"]))
    return {
        "run": 6722,
        "registration": src.REG,
        "sources": [PINS[6721]],
        "policies": POLICIES,
        "readers": READERS,
        "callsPerPolicy": int(v["flip"][0].size),
        "tolerance": TOL,
        "layout": "Policy, scenario, family, path, time. States append permutation index then replacement. Codes insert reader after policy and append service, first setting times two plus second. Decisions made before reading the probe. Flip -1 only observes; zero to three change just that input.",
    }, v


if __name__ == "__main__":
    io.save(DEST, *report())
