"""Two-station dispatch with a reactive synthetic partner and shared exogenous noise."""

from dataclasses import dataclass

import numpy as np

SEEDS = {"a": 480101001, "b": 480201001}
TRAIN = 24576
TEST = 512
ERROR = np.array([0.15, 0.05, 0.12])


@dataclass(frozen=True)
class Episodes:
    past: np.ndarray
    costs: np.ndarray
    group: np.ndarray
    start: np.ndarray
    span: np.ndarray
    reply: np.ndarray
    first: np.ndarray
    second: np.ndarray

    def play(self, a, f, g):
        idx = np.arange(len(a))
        r = self.reply[idx, a]
        choice = f[idx, a, r]
        y = self.first[idx, a]
        last = g[idx, a, r, y, choice]
        z = self.second[idx, a, choice]
        return np.stack((a, r, choice, y, last, z), axis=1)


def positions(start, group):
    return start ^ np.isin(group, [1, 2]), start ^ (group == 1)


def rollout(start, group, uniform, accept, adjust):
    """Independent of the agents. One potential response per legal intervention."""
    early, late = positions(start, group)
    assigned = (uniform[:, 0, None] < accept) & (np.arange(3) == 2)
    first = np.where(assigned, 0, early[:, None]) ^ (uniform[:, 1, None] < 0.08)
    sensor = (group[:, None] == 3) & (np.arange(3) == 0)
    reply = first ^ sensor ^ (uniform[:, 2, None] < ERROR)
    conflict = first[:, :, None] == np.arange(2)
    react = conflict & (uniform[:, 3, None, None] < adjust)
    second = (
        np.where(assigned, 0, late[:, None])[:, :, None]
        ^ react
        ^ (uniform[:, 4, None, None] < 0.08)
    )
    return reply, first, second


def reference(start, group, accept, adjust):
    """Privileged conditional law. The planner still has to observe R and Y."""
    early, late = positions(start, group)
    a = np.arange(3)
    w = accept * (a == 2)
    sy = 0.08 + 0.84 * early[:, None]
    py = (1 - w) * sy + w * 0.08
    error = np.where((group[:, None] == 3) & (a == 0), 1 - ERROR, ERROR)
    pr = py * (1 - error) + (1 - py) * error
    given = np.stack((py * error / (1 - pr), py * (1 - error) / pr), axis=2)
    accepted = np.stack((w * 0.92 / (1 - py), w * 0.08 / py), axis=2)
    default = (1 - accepted) * late[:, None, None]
    change = adjust * np.eye(2)
    pz = 0.08 + 0.84 * (
        default[:, :, :, None] * (1 - change) + (1 - default[:, :, :, None]) * change
    )
    return pr, given, np.repeat(pz[:, :, None], 2, axis=2)


def generate(rng, size, train):
    group = rng.permutation(np.arange(size) % 4)
    start = rng.integers(2, size=size)
    span = np.where(group == 0, 0, 2 * rng.integers(1, 5, size=size) - int(train))
    checked = rng.random((size, 12)) < 0.35
    recent = np.arange(12) >= 12 - span[:, None]
    flip = recent & ((group[:, None] != 3) | ~checked)
    noise = rng.random(checked.shape) < np.where(checked, 0.035, 0.15)
    station = start[:, None] ^ flip ^ noise
    past = np.stack((checked, station), axis=2)
    costs = np.column_stack(
        (np.zeros(size), rng.choice([0.05, 0.2, 0.45, 0.8], size=(size, 2)))
    )
    outputs = rollout(
        start, group, rng.random((size, 5)), *((0.72, 0.70) if train else (0.55, 0.84))
    )
    return Episodes(past, costs, group, start, span, *outputs)


def training(split):
    rng = np.random.default_rng(SEEDS[split])
    h = generate(rng, TRAIN, True)
    idx = np.arange(TRAIN)
    a = rng.integers(3, size=TRAIN)
    f = rng.integers(2, size=TRAIN)
    return h.past, a, h.reply[idx, a], f, h.first[idx, a], h.second[idx, a, f]


def test_world(split):
    return generate(np.random.default_rng(SEEDS[split] + 1), TEST, False)


class Record:
    """Correction journal. The operator can revoke or reinstate by ID only."""

    def __init__(self, past):
        self.original = past.copy()
        self.changes = {1: (11, 1 - past[:, -1, 1])}
        self.void = set()

    def retract(self, key):
        if key not in self.changes:
            raise KeyError(key)
        self.void.add(key)

    def restore(self, key):
        self.void.remove(key)

    def events(self):
        seq = self.original.copy()
        for key, (t, value) in self.changes.items():
            if key not in self.void:
                seq[:, t, 1] = value
        return seq
