"""R1730. Spend one accelerated correction, without seeing the current error."""

from itertools import product

import numpy as np
import rtm_trust_cause_hidden as hidden
import rtm_trust_cause_reply_commitment as seal
import torch

HOLD = "642f60a96ef2f38ce07c89aadf316a6803d73f70c361a4c56c957f6fec340349"
PATH = seal.root / "rtm-autoresearch-1730-early.npz"
NAMES = ("value", "error", "variance", "gap")
BITS = np.array(list(product(range(2), repeat=8)), int)
PREFIX = np.zeros_like(BITS)
for j in range(1, 8):
    PREFIX[:, j] = PREFIX[:, j - 1] * 2 + BITS[:, j - 1]
RATES = [hidden.histories(t)[3]["ordered"] for t in range(8)]
MASS = np.prod(
    np.stack(
        [
            np.where(BITS[:, t], r[PREFIX[:, t]], 1 - r[PREFIX[:, t]])
            for t, r in enumerate(RATES)
        ]
    ),
    axis=0,
)


def read(training=False):
    path, lock = (
        (seal.hist.train.PATH, seal.hist.TRAIN) if training else (seal.panel.PATH, HOLD)
    )
    assert seal.sha(path) == lock
    with np.load(path, allow_pickle=False) as f:
        latest, q, z = f["latest"], f["weight"], f["joint"]
    check = latest == np.arange(64)
    assert (check.sum(1) == 8).all()
    index = np.cumsum(check, 1) - 1
    assert np.array_equal(
        np.maximum.accumulate(np.where(check, np.arange(64), -1), axis=1), latest
    )
    assert z.shape == (3, len(latest), 64, 4, 2)
    p = z[..., 1].sum(-1)
    np.testing.assert_allclose(q.sum(0), (index >= 0).astype(float), rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        (q * p[:2]).sum(0)[index >= 0], p[2][index >= 0], rtol=0, atol=1e-10
    )
    return check, index, q, p, z


def flip(rate, received):
    return rate * (1 - received) / ((1 - rate) * received + rate * (1 - received))


def signals(q, received, alternative, r):
    # Inputs are ordered by the observed response, never by its correctness.
    e = flip(r, q)
    d2 = (received - alternative) ** 2
    v = e * (1 - e)
    return np.stack([v * d2, e, v, np.broadcast_to(d2, np.shape(v))], axis=-1)


def opportunities(data):
    check, _, q, p, _ = data

    def at(x):
        return x[:2, check].reshape(2, len(check), 8)

    weight, received = at(q), at(p)
    return [
        signals(
            weight[:, :, i, None],
            received[:, :, i, None],
            received[::-1, :, i, None],
            r,
        )
        for i, r in enumerate(RATES)
    ]


def thresholds(values):
    # Future utility averaged over training histories at each observable prefix.
    future = np.zeros((256, values[0].shape[-1]))
    limits = []
    for t in reversed(range(8)):
        continuation = future.reshape(-1, 2, future.shape[-1]).transpose(1, 0, 2)
        limits.append(continuation)
        error = values[t][..., 1:2]
        wait = (1 - error) * continuation[0] + error * continuation[1]
        best = np.maximum(values[t], wait).mean(1)
        r = RATES[t][:, None]
        future = (1 - r) * best[0] + r * best[1]
    return limits[::-1]


def select(values, limits):
    rows = values[0].shape[1]
    chosen = np.full((rows, len(BITS), values[0].shape[-1]), -1, dtype=np.int8)
    for t, (v, lim) in enumerate(zip(values, limits, strict=True)):
        # The correction bit becomes known by the next opportunity, not now.
        # Marginalize waiting values over that bit given the received reply.
        error = v[..., 1:2]
        wait = (1 - error) * lim[0] + error * lim[1]
        stop = (v >= wait) if t < 7 else np.ones_like(v, dtype=bool)
        take = stop[BITS[:, t], :, PREFIX[:, t]].transpose(1, 0, 2)
        chosen[(chosen < 0) & take] = t
    assert ((chosen >= 0) & (chosen < 8)).all()
    return chosen


def build():
    train = opportunities(read(True))
    held = opportunities(read())
    limits = thresholds(train)
    chosen = select(held, limits)
    np.testing.assert_allclose(MASS.sum(), 1, atol=1e-12, rtol=0)
    for t in range(8):
        node = chosen.reshape(len(chosen), 2 ** (t + 1), -1, len(NAMES))
        assert ((node <= t) == (node[:, :, :1] <= t)).all()
    return {
        "names": np.array(NAMES),
        "paths": BITS,
        "mass": MASS,
        "limits": np.concatenate(limits, 1),
        "chosen": chosen,
        "source": np.array(HOLD),
        "training": np.array(seal.hist.TRAIN),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = build()
    seal.hist.noise.pairs.base.save(doc, PATH)
    print(seal.sha(PATH))
