"""A simulated delivery service with real graph interventions and logged errors."""

from dataclasses import dataclass, replace

import numpy as np
from route_graph import reach, table

SEEDS = {"a": 484101001, "b": 484201001}
TRAIN = 16384
CHUNK = 64


@dataclass
class Delivery:
    earlier: np.ndarray
    current: np.ndarray
    group: np.ndarray
    log_ids: np.ndarray
    log_values: np.ndarray
    task_ids: np.ndarray
    probe_ids: np.ndarray
    fees: np.ndarray

    def public(self):
        ref = table()
        matches = ref[self.log_ids] == self.log_values[..., None]
        return (
            matches[:, :12],
            matches[:, 12:],
            ref[self.task_ids],
            ref[self.probe_ids],
            self.fees,
        )

    def edit(self, rows):
        log = self.log_values.copy()
        log[rows, 0] ^= 1
        return replace(self, log_values=log)

    def probe(self, actions):
        if (
            len(actions) != len(self.current)
            or (actions < -1).any()
            or (actions > 2).any()
        ):
            raise ValueError("one probe or skip")
        result = np.full(len(actions), -1, dtype=np.int64)
        for i in np.flatnonzero(actions >= 0):
            result[i] = reach(self.current[i], self.probe_ids[i, actions[i]])
        return result

    def deliver(self):
        return np.asarray(
            [
                [reach(s, t) for t in pair]
                for s, pair in zip(self.current, self.task_ids, strict=True)
            ]
        )

    def dump(self):
        return {key: value.tolist() for key, value in vars(self).items()}


def make(seed, train=False, per=128):
    rng = np.random.default_rng(seed)
    n = TRAIN if train else per * 4
    if train:
        noisy = rng.integers(2, size=n)
        flip = (rng.random(n) < np.where(noisy, 0.8, 0.2)).astype(int)
        rate = np.where(noisy, 0.24, 0.06)
    else:
        noisy, flip = divmod(rng.permutation(np.repeat(np.arange(4), per)), 2)
        rate = np.where(noisy, 0.32, 0.03)
    prior = rng.integers(64, size=n)
    current = prior ^ (flip << rng.integers(6, size=n))
    # One single-link target, a second composite target, and three distinct interventions.
    first = rng.integers(6, size=n)
    second = rng.integers(30, 34, size=n) if train else rng.integers(34, 40, size=n)
    tasks = np.column_stack((first, second))
    earlier = np.column_stack(
        (
            np.broadcast_to(np.arange(6), (n, 6)),
            6 + rng.random((n, 14)).argsort(1)[:, :6],
        )
    )
    recent_key = rng.random((n, 15))
    recent_key[np.arange(n), first] = 2
    ids = np.column_stack((earlier, recent_key.argsort(1)[:, :4]))
    key = rng.random((n, 22))
    key[np.arange(n), second - 20] = 2
    probes = np.column_stack(
        (
            20 + key[:, :10].argmin(1),
            30 + key[:, 10:14].argmin(1),
            34 + key[:, 14:].argmin(1),
        )
    )
    probes = np.take_along_axis(probes, rng.random((n, 3)).argsort(1), axis=1)
    ref = table()
    observed = np.column_stack(
        (ref[earlier, prior[:, None]], ref[ids[:, 12:], current[:, None]])
    )
    observed ^= (rng.random((n, 16)) < rate[:, None]).astype(np.uint8)
    fees = rng.choice([0.04, 0.14, 0.35, 0.8], size=(n, 3))
    return Delivery(
        prior, current, noisy * 2 + flip, ids, observed, tasks, probes, fees
    )
