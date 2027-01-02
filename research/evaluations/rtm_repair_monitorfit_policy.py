"""R7330. Separate archive quality from inspection error with trusted control replies."""

import math

import numpy as np
import rtm_repair_freshtrust_data as known
import rtm_repair_originprobe_policy as fresh
import rtm_repair_peercheck_policy as peer
from rtm_repair_farbank_tools import execute as control

io, PINS, H = peer.io, peer.PINS, peer.H
REG = "f45b048c0c1e12c8b118c12120debd1d9153b7d6"
SOURCES = (7132, 7321, 7327)
GRID = np.array([(p, e) for p in peer.LEVELS for e in (0.05, 0.2, 0.35)])
ENV = np.vstack([GRID, [[0.70, 0.10], [0.85, 0.20]]])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-monitorfit-{label}.json"


DEST = file(7330, "policy")


def binomial(n, r):
    k = np.arange(n + 1)
    return (
        np.array([math.comb(n, int(i)) for i in k])
        * r[:, None] ** k
        * (1 - r[:, None]) ** (n - k)
    )


def counts(env):
    p, e = env.T
    r = e + (1 - 2 * e) * 2 * (1 - p) / 3
    return binomial(16, e)[:, :, None] * binomial(15, r)[:, None, :]


def fit():
    law = counts(GRID)
    prob = law.transpose(1, 2, 0)
    controls = prob.sum(1, keepdims=True)
    other = prob.sum(0, keepdims=True)
    use = np.stack(
        np.broadcast_arrays(
            prob,
            other,
            controls * (GRID[:, 0] == 0.7),
            other * (GRID[:, 1] == 0.2),
            ((GRID[:, 0] == 0.7) & (GRID[:, 1] == 0.2)).astype(float),
        ),
        2,
    )
    post = use / use.sum(-1, keepdims=True)
    means = np.full((17, 16, 8, 2), -1.0)
    means[:, :, :5] = post @ GRID
    means[:, :, 7] = means[:, :, 0]
    pe = post @ (GRID[:, 0] * GRID[:, 1])
    return means, pe, post


def observations():
    old = io.load(peer.DEST, PINS[7321])
    new = io.load(fresh.DEST, PINS[7327])
    return {
        k: np.concatenate([old[k], new[k][None]], axis=0)
        for k in ("q", "matches", "response")
    }


def calibration(data):
    replies, matching = peer.old.cal.responses(data, control)
    rows = np.arange(16)
    return {
        "reference": replies[rows, rows % 2],
        "controlMatch": matching[0, rows % 2, :, rows],
    }


def decide(q, matches, mean, pe):
    if (
        q.shape != (8, 4, 16)
        or not ((q >= 0) & (q <= 1)).all()
        or matches.shape != (8, 4, 2, 2, 16)
        or not np.isin(matches, [-1, 1]).all()
    ):
        raise ValueError("Incomplete observed signs")
    actions = [0, 1, 2, 3, 4, 7]
    # Integrate the product p*e before the current observation. Only
    # the last plug-in ablation deliberately discards posterior covariance.
    p, e = np.moveaxis(mean[:, :, actions], -1, 0)
    product = np.concatenate([pe, (p * e)[..., -1:]], -1)
    correct, error = p - product, product
    rest = (1 - p) / 3
    wrong = (e - error) / 3
    agree = np.stack([correct, rest - wrong, rest - wrong, rest - wrong], -1)
    disagree = np.stack([error, wrong, wrong, wrong], -1)
    state = np.empty((8, 17, 16, 4, 2, 2, 16, 8), np.int8)
    for w, v, b in np.ndindex(4, 2, 2):
        sign = matches[:, w, v, b]
        eq = sign[:, None, None, :, None, None] == H[:, v]
        geometry = np.stack([q[:, w], q[:, w], 1 - q[:, w], 1 - q[:, w]], -1)
        prob = (
            np.where(eq, agree[:, :, None], disagree[:, :, None])
            * geometry[:, None, None, :, None, :]
        )
        keep = (prob @ (H > 0)) / prob.sum(-1, keepdims=True)
        edit = np.ones((8, 17, 16, 16, 8, 2), np.int8)
        edit[..., actions, :] = np.where(keep >= 0.5 - 1e-12, 1, -1)
        edit[..., 6, v] = sign[:, None, None, :]
        state[:, :, :, w, v, b] = ((edit * H[w])[..., None, :] == H).all(-1).argmax(-1)
    return state


def report():
    ref = calibration(io.load(known.DEST, PINS[7132]))
    obs = observations()
    mean, prod, post = fit()
    state = decide(obs["q"], obs["matches"], mean, prod)
    return {
        "run": 7330,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "grid": GRID.tolist(),
        "layout": "16 trusted and 16 target checks. State axes panel, C, K, starting orientation, probed variant, error, slot, action. Joint, no controls, controls only, peer at .2, fixed, keep, follow, plug-in. -1 means no estimate.",
    }, {**ref, **obs, "state": state, "mean": mean, "product": prod, "posterior": post}


if __name__ == "__main__":
    io.save(DEST, *report())
