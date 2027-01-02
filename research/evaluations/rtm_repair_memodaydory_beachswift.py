"""Reduce the response signature for an exact one-test decision."""

import json

import numpy as np
import rtm_repair_memodaydory_woodmerlin as d

c = d.c
SEEDS = range(61801001, 61801009)


def small(record):
    h, k = c.candidates(record)
    _, _, _, test, query = record
    settings = np.column_stack((np.tile(query, (4, 1)), test))

    def compress(m):
        v = c.apply(m[:, None, None], settings)
        y = v @ [1, 2, 4]
        return np.stack([np.bincount(q, minlength=8) for q in y.T])

    x, y = map(compress, (h, k))
    mask = 5 * c.LIFE[:, 1] + 2 * c.LIFE[:, 2]
    # For each possible output, match the complementary H code to each K code.
    need = np.arange(8)[None, :, None] ^ (
        mask[:, None, None] & np.arange(8)[None, None, :]
    )
    total = np.einsum("pijk,pk->ipj", x[:, need], y)
    probe = total.reshape(8, 4, 2, 4)
    q = probe[:, 0].sum(1)
    fixed = q[:, None, None, :] * (
        c.LIFE[:, :2, None, None] == np.arange(2)[None, None, :, None]
    )
    return np.concatenate((fixed, probe), 1)


def check(record):
    z = small(record)
    w = c.fold(record)
    ref = np.einsum("kry,abr->kaby", w, d.ONE.astype(int))
    assert np.array_equal(z, ref)
    return z, w


def estimate(m, priors):
    z = priors @ m
    z = z / z.sum(1, keepdims=True)
    p = z @ c.BITS
    return p, p > 0.5 + 1.0e-13


def compare(m, p):
    score, bits = estimate(m, p)
    assert np.allclose(score[0], score[1], rtol=0, atol=1.0e-13)
    return np.column_stack(
        (np.abs(np.diff(score[1:], axis=0)) > 1.0e-12, np.diff(bits[1:], axis=0))
    ).astype(int)


def sample(rng, e):
    record, key = c.wire(rng, 5 + e)
    z, w = check(record)
    truth = d.prior(d.ENV[e])
    actual = int(rng.choice(8, p=truth))
    code, _ = c.simulator(record, key, actual)
    a, b, t = c.READ[code, :3]
    p = np.stack(
        (np.ones(8), np.full(8, 13.0), d.prior(d.ENV[e], np.full(4, 0.5)), truth)
    )
    rows = (
        z[:, 0].sum(1),
        z[:, 0, a],
        z[:, 1, b],
        w[:, (c.READ[:, 0] == a) & (c.READ[:, 1] == b)].sum(1),
        z[:, 2, t],
    )
    s = np.stack([compare(r, p) for r in rows])
    assert not s[3, 0].any() and not s[:, 1, ::2].any()
    return s


def study(seeds=SEEDS):
    def trial(rng):
        return [sum(sample(rng, e) for _ in range(16)).tolist() for e in range(4)]

    return [trial(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
