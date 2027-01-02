"""Same natural channel, different copied sources and switching dynamics."""

import json
from fractions import Fraction as F

import numpy as np
from rtm_repair_memodaydory_mistfordfinch import a

SEEDS = range(164101001, 164101005)
MODELS = ((0.3, 0.0, 0.0), (0.5, 0.2, 0.25))
H = (0.0, 0.01, 0.05, 0.1, 0.2, 0.35, 0.5, 0.0)


def proof():
    rho = F(1, 2)
    laws = [(F(3, 10), F(0), F(0)), (F(1, 2), F(1, 5), F(1, 4))]

    def kernel(l, g, e, z, q, c):
        m = (1 - rho) * (q == 1) + rho / 5
        return g * (q == c) + (1 - g) * (e / 5 + (1 - e) * (l * (q == z) + (1 - l) * m))

    for z in range(1, 6):
        for q in range(1, 6):
            u, v = (kernel(*x, z, q, 1) for x in laws)
            assert u == v
            assert kernel(*laws[1], z, q, 2) - v == F((q == 2) - (q == 1), 5)
            for r in range(1, 6):
                assert u * kernel(*laws[0], z, r, 1) == v * kernel(*laws[1], z, r, 1)
    # Reusing the validity coin breaks the repeated independent-draw argument.
    cov = [((1 - g) * (1 - e)) ** 2 * l * (1 - l) for l, g, e in laws]
    assert cov == [F(21, 100), F(9, 100)]
    return list(map(str, cov))


def channel(state, models=MODELS):
    return tuple(np.where(state, y, x) for x, y in zip(*models))


def switched(rng, m, h, L=16, flip=False):
    initial = rng.integers(2, size=m)
    moves = rng.random((L, m)) < h
    if flip:
        moves[-1] = True
    z = np.vstack([initial, moves])
    return np.bitwise_xor.accumulate(z, axis=0)


class Archive:
    def __init__(self, rng, states, size=6, models=MODELS):
        shape = states.shape
        l, g, e = channel(states, models)

        def uniform():
            return rng.integers(1, size, size=shape)

        def draw():
            return np.where(rng.random(shape) < 0.5, 1, uniform())

        self._truth = draw()
        self._copy = rng.random(shape) < g
        self._other = np.where(
            rng.random(shape) < e,
            uniform(),
            np.where(rng.random(shape) < l, self._truth, draw()),
        )
        self.source = 1
        self.calls = 0

    def ask(self, inject):
        assert self.source == 1
        try:
            self.source = 2 if inject else 1
            self.calls += self._copy.size
            return np.where(self._copy, self.source, self._other)
        finally:
            self.source = 1


def odds(log, size=6, g=0.2):
    u = 0.5 / (size - 1)
    return np.where(log == 1, 1 - g / (0.5 + u), np.where(log == 2, 1 + g / u, 1.0))


def filter_state(ratios, h=0.05):
    p = np.full(ratios.shape[1], 0.5)
    for v in ratios:
        w = p * v
        p = h + (1 - 2 * h) * w / (1 - p + w)
    return p


def direct(ratios, h=0.05):
    left = right = np.full(ratios.shape[1], 0.5)
    for v in ratios:
        r = v * right
        left, right = (1 - h) * left + h * r, h * left + (1 - h) * r
    return right / (left + right)


def trial(seed, k, n=2048):
    rng = np.random.default_rng(seed)
    states = switched(rng, 2 * n, H[k], flip=k == 7)
    archive = Archive(rng, states[:-1])
    response = archive.ask(True)
    other = archive.ask(False)
    assert archive.calls == 64 * n and archive.source == 1
    r = odds(response)
    p = filter_state(r)
    ref = direct(r)
    err = float(abs(p - ref).max())
    assert err < 2e-12
    exact = filter_state(r, H[k])
    rates = {
        "memory": p,
        "direct": ref,
        "natural": filter_state(odds(other, g=0.0)),
        "fixed": filter_state(r, 0.0),
        "last": filter_state(r[-1:], 0.0),
        "four": filter_state(r[-4:], 0.0),
        "eight": filter_state(r[-8:], 0.0),
        "known": 1 - exact if k == 7 else exact,
    }
    pred = {name: (v > 0.5 + 1e-12).astype(int) for name, v in rates.items()}
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    y = states[-1]
    return a.report(
        y,
        y,
        pred,
        error=err,
        tied=int((abs(p - 0.5) <= 1e-12).sum()),
        conflict=int((response != other).sum()),
        changed=int((pred["memory"] != pred["natural"]).sum()),
    )


def batch(seed):
    return [proof(), [trial(seed + 100 * k, k) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
