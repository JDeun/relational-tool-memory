"""Generate private worlds, evidence and exactly one disposable byte probe."""

from dataclasses import dataclass

import numpy as np
from rtm_relay_protocol import TEST, TRAIN, Evidence, seed


def table(values):
    return bytes(values.tolist()) + bytes(range(len(values), 256))


def result(values):
    return list(b"\x00\x01".translate(table(values[:2])).translate(table(values[2:])))


class Probe:
    def __init__(self, truth):
        self._tools = (table(truth[:2]), table(truth[2:]))
        self.used = False

    def __call__(self, action):
        if self.used or not 0 <= action < 6:
            raise ValueError("invalid probe")
        self.used = True
        step = int(action >= 2)
        return bytes([action - 2 * step]).translate(self._tools[step])[0]


@dataclass
class World:
    evidence: Evidence
    truth: np.ndarray
    task: np.ndarray
    damage: np.ndarray

    def answers(self):
        return np.array([result(row) for row in self.truth])

    def ledger(self, corrupt):
        events = self.evidence.select(slice(None))
        if corrupt:
            ids = np.arange(len(events))
            events.audit[ids, self.damage // 3, self.damage % 3] ^= 1
        return events


def population(rep, train):
    random = np.random.default_rng(seed(rep, 0 if train else 1))
    n = TRAIN if train else TEST
    # Initial column, independent of stage two. Only off-diagonal tag pairs train.
    left = random.integers(0, 4, n)
    right = (left + random.integers(1, 4, n)) % 4 if train else left.copy()
    tags = np.stack((left, right), axis=1)
    task = np.zeros(n, dtype=int) if train else random.permutation(np.arange(n) % 4)
    h0 = random.integers(3, size=n)
    h1 = np.where(random.random(n) < 0.74, h0, random.integers(3, size=n))
    h1 = np.where(task == 1, (h0 + random.integers(1, 3, n)) % 3, h1)
    modes = np.stack([h0, h1], axis=1)

    def quality(preferred):
        return np.where(
            preferred[:, :, None] == np.arange(3),
            np.array([0.96, 0.89, 0.94, 0.98])[tags, None],
            np.array([0.28, 0.47, 0.39, 0.34])[tags, None],
        )

    # Extra historical test with independently checked outcome, not the query.
    audit = (random.random((n, 2, 3)) < quality(modes)).astype(int)
    current = np.where(
        (task == 3)[:, None], (modes + random.integers(1, 3, (n, 2))) % 3, modes
    )
    rates = quality(current)[:, [0, 0, 1, 1, 1, 1], :]
    truth = random.integers(4, size=(n, 6))
    reports = (
        truth[:, :, None]
        + (random.random((n, 6, 3)) >= rates) * random.integers(1, 4, size=(n, 6, 3))
    ) % 4
    # Two weaker sources copy the same report, preserving apparent agreement.
    for k in np.flatnonzero(task == 2):
        for s, part in enumerate((slice(None, 2), slice(2, None))):
            a, b = (current[k, s] + 1) % 3, (current[k, s] + 2) % 3
            reports[k, part, b] = reports[k, part, a]
    return World(Evidence(tags, reports, audit), truth, task, random.integers(0, 6, n))
