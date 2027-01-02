"""R7417. Independent checks of other tools, targeted by history/probe conflict."""

from math import comb

import numpy as np
import rtm_repair_forward_data as prior
import rtm_repair_forwardsource_tools as tools

io, PINS = prior.io, prior.PINS
REG = "effc915c026afb8d65fc8db0b08fa66d0ee51211"
RATES = np.array([[0.95, 0.65], [0.65, 0.95]])
COPY = np.arange(5) / 4
INDEPENDENT = 0.90


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-conflictaudit-{label}.json"


DEST = file(7417, "policy")


def inspect(d):
    pairs, extra = tools._plan(
        d["anchor"],
        d["historyExample"][:, 0],
        d["probes"],
        d["ticket"][:, 0],
        seed=741701,
    )
    replies = np.asarray(
        [
            [tools.execute(i // 2, w, row) for w in range(2)]
            for i, row in enumerate(extra)
        ]
    )
    agree = []
    for i, pair in enumerate(pairs):
        first = tools._programs(
            pair, d["probes"][i, d["chosen"][i, 2]], d["observed"][i, 2]
        )
        audit = tools._programs(pair, extra[i], replies[i])
        agree.append(first[:, None] == audit[None, :])
    if not np.array_equal(agree, np.broadcast_to(np.eye(2, dtype=bool), (16, 2, 2))):
        raise ValueError("New check is not diagnostic")
    peers = np.array(
        [np.flatnonzero(np.arange(16) // 2 != target) for target in range(8)]
    )
    return {
        "audit": extra,
        "replies": replies,
        "agree": np.asarray(agree),
        "peers": peers,
    }


def binom(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def allocated(k, conflict):
    if k not in range(1, 5) or not 0 <= conflict <= 1:
        raise ValueError("Invalid check budget")
    out = np.zeros((3, k + 1))
    for d in range(15):
        prob = binom(14, d, conflict)
        out[0, min(k, d)] += prob
        out[2, max(0, k - (14 - d))] += prob
        for m in range(k + 1):
            out[1, m] += prob * comb(d, m) * comb(14 - d, k - m) / comb(14, k)
    return out


def observation():
    h, q = RATES.T
    both = h * q
    h_only = h * (1 - q)
    q_only = q * (1 - h)
    neither = (1 - h) * (1 - q)
    joint = np.stack([both, h_only, q_only, neither], -1)
    observable = (joint + joint[:, ::-1]) / 2
    np.testing.assert_allclose(observable[0], observable[1], rtol=0, atol=1e-14)
    return joint, observable


def law(copy_history=False):
    joint, observable = observation()
    conflict = joint[:, 1:3].sum(1)
    # A single count always refers to matching H, including when H == Q.
    prob = np.stack([joint[:, 1] / conflict, joint[:, 0] / (1 - conflict)])
    independent = (1 - INDEPENDENT) + (2 * INDEPENDENT - 1) * prob
    tilt = np.asarray([int(copy_history), 1])
    conditional = (1 - COPY[:, None, None]) * independent + COPY[:, None, None] * tilt[
        None, :, None
    ]
    states = []
    allocation = []
    likelihood = []
    for k in range(1, 5):
        dist = allocated(k, float(conflict[0]))
        for m in range(k + 1):
            for u, v in np.ndindex(m + 1, k - m + 1):
                states.append((k, m, u, v))
                allocation.append(dist[:, m])
                likelihood.append(
                    binom(m, u, conditional[:, 0]) * binom(k - m, v, conditional[:, 1])
                )
    return {
        "joint": joint,
        "observable": observable,
        "states": np.asarray(states),
        "allocation": np.asarray(allocation),
        "likelihood": np.asarray(likelihood),
        "conditional": conditional,
    }


def decide(d):
    # Minimize error under the two equally weighted source reliabilities.
    def pick(x):
        return 0.5 + 0.5 * np.where(abs(x) > 1e-13, np.sign(x), 0)

    _, m, u, _ = d["states"].T
    dif = np.subtract(*np.moveaxis(d["likelihood"], -1, 0))
    known = pick(dif)
    mixed = pick(dif.mean(1, keepdims=True))
    majority = pick((2 * u - m)[:, None])
    return np.stack(np.broadcast_arrays(majority, mixed, known), -1)


def report():
    d = io.load(prior.DEST, PINS[7369])
    f = law()
    return {
        "run": 7417,
        "registration": REG,
        "sources": [PINS[7369]],
        "layout": "Held-out operation and language excluded. Each panel has 14 other eligible operation-language instances. States k, selected conflicts, matches to H in conflict and agreement groups. Priority: conflict, random, agreement. Likelihood by Q-copy rate and reliability world. Actions give probability of following H when target conflicts, for majority, mixture and known rate.",
    }, {**inspect(d), **f, "actions": decide(f), "rates": RATES, "copy": COPY}


if __name__ == "__main__":
    io.save(DEST, *report())
