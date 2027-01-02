"""Versioned evidence for a bank of four-state filters."""

import json

import numpy as np
import rtm_repair_memodaydory_tigerwren as t

ARM = "learned"
SEEDS = range(57201001, 57201009)


def kernel(y, a):
    f = np.where(y[..., None], t.Y, 1 - t.Y)
    f *= np.where(a[..., None] < 0, 1.0, np.where(a[..., None], t.A, 1 - t.A))
    return t.T * f[..., None, None, :]


class Tree:
    def __init__(self, y, a):
        self.y = y.copy()
        self.a = a.copy()
        self.rev = np.zeros_like(a)
        self.log = {}
        self.w = np.zeros((64, 12, 4, 4, 4))
        self.w[32:] = kernel(y, a)
        for i in range(31, 0, -1):
            self.w[i] = self.w[i * 2] @ self.w[2 * i + 1]

    def edit(self, date, site, revision, before, new):
        if date not in range(32) or site not in range(12) or self.a[date, site] < 0:
            raise ValueError("unobserved")
        key = (date, site, revision)
        if key in self.log:
            if self.log[key] != (before, new):
                raise ValueError("conflict")
            return 0
        if (
            self.rev[date, site] + 1 != revision
            or self.a[date, site] != before
            or new != 1 - before
        ):
            raise ValueError("order")
        self.log[key] = (before, new)
        self.rev[date, site] = revision
        self.a[date, site] = new
        i = date + 32
        self.w[i, site] = kernel(self.y[date, site], self.a[date, site])
        n = 0
        while i > 1:
            i //= 2
            self.w[i, site] = self.w[2 * i, site] @ self.w[2 * i + 1, site]
            n += 1
        return n

    def state(self):
        return t.normalize(self.w[1, :, :, 0, :])[None]


def direct(tree, duplicate=None):
    last = t.start((1, 12), ARM)
    for day, (y, a) in enumerate(zip(tree.y, tree.a, strict=True)):
        last = t.observe(last, ARM, y[None])
        last = t.update(last, a[None], (a >= 0)[None])
        if duplicate is not None and day == duplicate[0]:
            for _ in range(2):
                last = t.update(last, a[None], (np.arange(12) == duplicate[1])[None])
    return last


def read(state, y):
    values = t.pred(state, ARM)
    p, code = t.decisions(values)
    new = t.observe(state, ARM, y[None])
    return state, values, p > 0.5 + 1.0e-13, code, t.plan(new, ARM)


def check(tree, y):
    a = read(tree.state(), y)
    b = read(direct(tree), y)
    diff = max(float(np.abs(a[j] - b[j]).max()) for j in (0, 1))
    assert diff < 1.0e-11 and all(np.array_equal(a[j], b[j]) for j in (2, 3, 4))
    return a, diff


def run(y, a, day, site):
    v = int(a[day, site])
    corrupt = a.copy()
    corrupt[day, site] = 1 - v
    tree = Tree(y[:32], corrupt)
    states = []
    errors = []
    duplicate = 0.0
    for version in range(4):
        if version:
            event = (day, site, version, 1 - v, v)
            assert tree.edit(*event) == 5
            assert tree.edit(*event) == 0
            v = 1 - v
        row, diff = check(tree, y[32])
        states.append(row)
        errors.append(diff)
        if version == 1:
            assert np.array_equal(tree.a, a)
            duplicate = float(
                np.abs(t.pred(direct(tree, (day, site)), ARM) - row[1]).max()
            )
    for i in (0, 1):
        assert all(
            x.tobytes() == z.tobytes()
            for x, z in zip(states[i], states[i + 2], strict=True)
        )
    return [
        day,
        max(errors),
        duplicate,
        *[
            int(not np.array_equal(x, z))
            for x, z in zip(states[0], states[1], strict=True)
        ],
    ]


def trial(rng, spec):
    rows = t.generate(rng, spec, 8)
    picked = t.run(rows, ARM)[0]
    records = np.where(picked, rows[:-1, 1], -1)
    result = []
    for i in range(8):
        day = [0, 15, 27, 31][i % 4]
        site = int(rng.choice(np.flatnonzero(picked[day, i])))
        result.append(run(rows[:, 0, i], records[:, i], day, site))
    return result


def study(seeds=SEEDS):
    def cases(rng):
        return [trial(rng, spec) for spec in t.LAWS]

    return [cases(np.random.default_rng(s)) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
