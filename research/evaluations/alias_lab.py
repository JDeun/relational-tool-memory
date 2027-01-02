"""Real Python string functions behind opaque, swappable aliases. No model imports."""

import itertools
from dataclasses import dataclass

import numpy as np

OPS = (str.lower, str.upper, str.title, str.swapcase, str.casefold)
PAST = ("aBc", "team 3", "Zwei Worte", "AT THE SEA", "eBay UK", "One DAY", "Äpfel Tee")
NOW = ("Red bus", "STRASSE", "iPhone X", "Blue Bird", "ça Va", "PASTA 7", "grüner Tee")
PROBES = ("grOße WELT", "SHARP ß", "test name", "Green TEA")
FINAL = ("ßlUe bIRd", "großES vENN", "beißT HEUte")
SEEDS = {"a": 482101001, "b": 482201001}
TRAIN = 12288
PER_GROUP = 64
FEE = (0.06, 0.25, 0.65, 1.40)


def answers(order, text):
    return [OPS[k](text) for k in order]


def codes(order, text):
    values = answers(order, text)
    return [values.index(v) for v in values]


def observe(order, mapping, text, rate, keep, rng):
    n = len(order)
    # The role calls are public. Alias calls only disclose recorded outputs.
    reference = answers(order, text)
    logged = []
    for role in mapping:
        if rng.random() >= keep:
            logged.append(None)
        else:
            if rng.random() < rate:
                role = int(rng.integers(n))
            logged.append(OPS[order[role]](text))
    return [
        [int(value is None or value == candidate) for candidate in reference]
        for value in logged
    ]


@dataclass
class Lab:
    n: int
    old: np.ndarray
    recent: np.ndarray
    target: np.ndarray
    fee: np.ndarray
    codes: np.ndarray
    original: np.ndarray
    current: np.ndarray
    roles: np.ndarray
    texts: np.ndarray
    kind: np.ndarray

    def call(self, action):
        """The only observation of a submitted challenge is this selected output."""
        if len(action) != len(self.kind):
            raise ValueError("Batch mismatch")
        out = np.full(len(action), -1, dtype=int)
        for i, j in enumerate(action):
            if j == -1:
                continue
            if not 0 <= j < self.n:
                raise ValueError("Bad probe")
            text = PROBES[self.texts[i, 5]]
            result = OPS[self.roles[i, self.current[i, j]]](text)
            out[i] = answers(self.roles[i], text).index(result)
        return out

    def deliver(self, pairs):
        """Return the two real responses for each ordered pair and the desired responses."""
        if (
            pairs.shape != self.target.shape
            or np.any((pairs < 0) | (pairs >= self.n))
            or np.any(pairs[:, 0] == pairs[:, 1])
        ):
            raise ValueError("Bad pair")
        actual = []
        desired = []
        for i, (pair, requested) in enumerate(zip(pairs, self.target, strict=True)):
            text = FINAL[self.texts[i, 6]]
            reference = answers(self.roles[i], text)
            assert len(set(reference)) == self.n
            actual.append([OPS[self.roles[i, self.current[i, j]]](text) for j in pair])
            desired.append([reference[k] for k in requested])
        return np.array(actual), np.array(desired)

    def edited(self):
        # Replace old observation at the same ID (phase 0, time 0, alias 0).
        revised = self.old.copy()
        for i, order in enumerate(self.roles):
            row = revised[i, 0, 0]
            new = int(np.flatnonzero(row == 0)[0])
            reference = answers(order, PAST[0])
            row[:] = np.equal(reference, reference[new])
        return revised

    def truth(self):
        ids = {row: i for i, row in enumerate(itertools.permutations(range(self.n)))}
        return np.array([ids[tuple(a)] for a in self.current])


def make(seed, n, train=False, per=PER_GROUP):
    if n not in (4, 5) or (train and n != 4):
        raise ValueError("Train on four roles, evaluate on four or five")
    rng = np.random.default_rng(seed)
    records = []
    for i in range(TRAIN if train else per * 4):
        if train:
            noisy = int(rng.integers(2))
            rate = (0.08, 0.34)[noisy]
            switched = int(rng.random() < (0.65, 0.15)[noisy])
        else:
            noisy, switched = divmod(i // per, 2)
            rate = (0.04, 0.44)[noisy]
        roles = rng.permutation(n)
        before = rng.permutation(n)
        after = before.copy()
        p, q = rng.choice(n, size=2, replace=False)
        if switched:
            after[p], after[q] = after[q], after[p]
        texts = [
            0,
            *rng.choice(np.arange(1, len(PAST)), 2, replace=False),
            *rng.choice(len(NOW), 2, replace=False),
            rng.integers(len(PROBES)),
            rng.integers(len(FINAL)),
        ]
        old = [observe(roles, before, PAST[t], rate, 1, rng) for t in texts[:3]]
        recent = [observe(roles, after, NOW[t], rate, 0.55, rng) for t in texts[3:5]]
        target = rng.choice(n, size=2, replace=False)
        records.append(
            (
                old,
                recent,
                target,
                rng.choice(FEE),
                codes(roles, PROBES[texts[5]]),
                before,
                after,
                roles,
                texts,
                noisy * 2 + switched,
            )
        )
    return Lab(n, *(np.array(x) for x in zip(*records, strict=True)))
