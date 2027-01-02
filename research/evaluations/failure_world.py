"""Procedural local routing failures. Policies receive only the public history and tool outputs."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

PAIRS = np.array(list(combinations(range(4), 2)))
SEED = {"a": 478101001, "b": 478201001}
TRAIN = 192 * 64
COUNT = 512


def execute(cause, route, bypass):
    """Route 0 is recommended. Route 1 replaces it. An outage blocks both locally."""
    valid = np.asarray(cause) == 1
    blocked = np.asarray(cause) != 0
    correct_route = (np.asarray(route) == 0) == valid
    return (correct_route & (~blocked | np.asarray(bypass, dtype=bool))).astype(int)


def response(cause, sensor_error):
    return (
        np.stack([execute(cause, 1, False), execute(cause, 0, True)], axis=-1)
        ^ sensor_error
    )


def channel(shared):
    """Reference only. Sum over the two independent or coupled sensor errors."""
    a = np.zeros((3, 2, 2))
    for c in range(3):
        for x in range(2):
            for y in range(2):
                w = (
                    ((0.8 if x == 0 else 0.2) if x == y else 0.0)
                    if shared
                    else (0.08 if x else 0.92) * (0.08 if y else 0.92)
                )
                i, j = response(c, np.array([x, y]))
                a[c, i, j] += w
    return a


@dataclass(frozen=True)
class Public:
    past: np.ndarray
    query: np.ndarray
    n: np.ndarray
    costs: np.ndarray


@dataclass(frozen=True)
class Exam:
    public: Public
    cause: np.ndarray
    error: np.ndarray
    oracle: np.ndarray
    group: np.ndarray
    pair: np.ndarray

    def tool(self, idx, action):
        """Execute precisely the requested test for each selected row."""
        if not np.all(np.isin(action, [3, 4])):
            raise ValueError("Only X and Y are checks")
        out = execute(self.cause[idx], action == 3, action == 4)
        return out ^ self.error[idx, action - 3]


def relation(rng, context, pairs):
    size = len(context)
    batch = np.arange(size)
    first, second = PAIRS[pairs].T
    i = context[batch, :, first]
    j = context[batch, :, second]
    parity = rng.integers(2, size=(size, 1))
    key = np.where(parity, i ^ j, i * 2 + j)
    # Balanced support over the three possible causes, plus one random repeated cell.
    code = np.column_stack(
        (rng.random((size, 3)).argsort(1), rng.integers(3, size=size))
    )
    return code[batch[:, None], key]


def simulate(seed, size, training):
    rng = np.random.default_rng(seed)
    idx = np.arange(size)
    context = rng.integers(2, size=(size, 25, 4))
    group = np.full(size, -1) if training else rng.permutation(idx % 4)
    if training:
        available = np.array([0, 1, 4, 5])
        pos = rng.integers(4, size=size)
        original = available[pos]
        recent = available[(pos + rng.integers(1, 4, size=size)) % 4]
        span = rng.choice([0, 0, 8, 12], size=size)
    else:
        original = rng.choice([2, 3], size=size)
        recent = 5 - original
        span = np.where(group == 1, 6, 0)
    past = relation(rng, context, original)
    new = relation(rng, context, recent)
    dominant = np.where(
        (np.arange(25) >= 24 - span[:, None]) & (span[:, None] > 0), new, past
    )
    # OOD: parity of three attributes, with coupled readout errors.
    tri = np.bitwise_xor.reduce(context[:, :, :3], axis=2)
    perm = rng.random((size, 3)).argsort(1)
    dominant[group == 3] = perm[idx[:, None], tri][group == 3]
    law = np.eye(3)[dominant] * 0.82 + 0.06
    labels = (rng.random((size, 25, 1)) > law.cumsum(2)).sum(2)
    error = (rng.random((size, 25, 2)) < 0.08).astype(int)
    error[group == 3] = rng.random(((group == 3).sum(), 25, 1)) < 0.2
    # End-of-incident audits on the old cases make both outcomes available.
    old = labels[:, :24].copy()
    replies = response(old, error[:, :24])
    bad = idx[group == 2]
    corrupted = 18 + rng.random((len(bad), 6)).argsort(1)[:, :2]
    old[bad[:, None], corrupted] = (old[bad[:, None], corrupted] + 1) % 3
    past = np.concatenate((context[:, :24], old[:, :, None], replies), axis=2)
    public = Public(
        past,
        context[:, 24],
        rng.choice([1, 2, 4], size=size),
        rng.choice([1 / 16, 1 / 4, 1 / 2, 1.0], size=(size, 2)),
    )
    oracle = (
        law[:, 24, :, None, None]
        * np.stack([channel(False), channel(True)])[(group == 3).astype(int)]
    )
    pair = np.where(group == 3, -1, np.where(span > 0, recent, original))
    return Exam(public, labels[:, 24], error[:, 24], oracle, group, pair)


def training(split):
    e = simulate(SEED[split], TRAIN, True)
    return e.public.past, e.public.query, e.cause


def exam(split):
    return simulate(SEED[split] + 1, COUNT, False)


class Ledger:
    """The edit changes one cause label. A retraction supplies no replacement value."""

    def __init__(self, public):
        self.original = public.past.copy()
        similar = (self.original[:, :, :4] == public.query[:, None]).sum(2)
        self.position = 23 - similar[:, ::-1].argmax(1)
        self.indices = np.arange(len(self.original))
        self.edits = {
            1: (self.position, (self.original[self.indices, self.position, 4] + 1) % 3)
        }
        self.invalid = set()

    def revoke(self, key):
        if key not in self.edits:
            raise KeyError(key)
        self.invalid.add(key)

    def apply_again(self, key):
        self.invalid.remove(key)

    def materialize(self):
        past = self.original.copy()
        for key, (pos, v) in self.edits.items():
            if key not in self.invalid:
                past[self.indices, pos, 4] = v
        return past
