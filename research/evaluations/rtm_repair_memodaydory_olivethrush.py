"""Certify fixed tie-broken predictions for a bounded family of error priors."""

import json

import numpy as np
import rtm_repair_memodaydory_hawthornjay as h

d = h.d
SEEDS = range(61201001, 61201009)
R = 1 + 11 * h.SUB.astype(object)
WEIGHTS = np.concatenate(
    [np.column_stack([b * R.sum(1), a * R]) for a, b in ((1, 4), (4, 1))]
)


def invariant(x):
    best = int((8 * x[0] + x[1:].sum(0)).argmax())
    diff = x[:, best : best + 1] - x
    for a, b in ((1, 4), (4, 1)):
        signed = b * diff[0] + a * diff[1:]
        worst = np.where(signed < 0, signed * 12, signed).sum(0)
        if (worst < (np.arange(len(worst)) < best)).any():
            return False
    return True


def test(z):
    one = z @ d.BITS
    rows = [np.column_stack((z.sum(1) - s, s)) for s in one.T] + [z]
    verdict = [invariant(x) for x in rows]
    brute = WEIGHTS @ z
    a = brute @ d.BITS
    first = 2 * a > brute.sum(1, keepdims=True)
    observed = np.column_stack((first, brute.argmax(1)))
    assert verdict == (observed == observed[0]).all(0).tolist()
    return [all(verdict), all(verdict[:2]), verdict[2], bool(h.allowed(z).all(0).any())]


def sample(rng, e):
    clean, _ = h.f.packet(rng, e[:3])
    loc = int(rng.integers(1, 9)) if rng.random() < e[3] else 0
    return test(h.mass(h.f.edit(clean, loc)))


def study(seeds=SEEDS):
    def trial(rng):
        return [np.sum([sample(rng, e) for _ in range(8)], 0).tolist() for e in d.TEST]

    return [trial(np.random.default_rng(t)) for t in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
