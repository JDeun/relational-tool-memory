"""Piecewise Bernoulli simulators. The policy sees only the selected interaction."""

import itertools
from dataclasses import dataclass

import numpy as np

PUBLIC = (
    (
        (0.3, 0.5, 0.9),
        (0.3, 0.2, 0.9),
        (0.3, 0.2, 0.1),
        (0.7, 0.2, 0.1),
        (0.7, 0.5, 0.1),
    ),
    (
        (0.4, 0.5, 0.9),
        (0.5, 0.4, 0.7),
        (0.6, 0.3, 0.5),
        (0.7, 0.2, 0.3),
        (0.8, 0.1, 0.1),
    ),
)
FAMILIES = ("single", "coupled", "break")
SEEDS = (502101001, 502102001)


def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def permute(x, gen):
    return np.take_along_axis(x, gen.random(x.shape).argsort(axis=1), axis=1)


def train_set(seed, batches, size, horizon):
    # Each update uses a different cohort. Only a selected outcome is returned.
    schedule = rng(seed, 1)
    policy = rng(seed, 2)
    coin = rng(seed, 3)
    levels = np.array([0.15, 0.50, 0.85])
    rows = np.arange(size)
    for _ in range(batches):
        family = schedule.integers(3, size=size)

        def redraw(family=family):
            sampled = schedule.integers(3, size=(size, 3))
            return np.where(
                (family == 2)[:, None],
                permute(np.tile(np.arange(3), (size, 1)), schedule),
                sampled,
            )

        idx = redraw()
        counts = np.zeros((size, 3))
        wins = counts.copy()
        # Random exploration plus discounted, observation-based use.
        jitter = policy.uniform(0.05, 0.85, size=size)
        history = []
        for _t in range(horizon):
            estimate = (0.7 + wins) / (1.4 + counts)
            pick = (
                estimate + 0.23 / np.sqrt(1 + counts) + policy.random((size, 3)) * 1e-7
            ).argmax(1)
            a = np.where(
                policy.random(size) < jitter, policy.integers(3, size=size), pick
            )
            y = (coin.random(size) < levels[idx[rows, a]]).astype(np.int64)
            history.append(np.stack((a, y), axis=-1))
            counts *= 0.965
            wins *= 0.965
            counts[rows, a] += 1
            wins[rows, a] += y
            mask = schedule.random(size) < np.where(family == 0, 0.06, 0.035)
            selected = schedule.integers(3, size=size)
            update = mask[:, None] & (
                (family != 0)[:, None] | (np.arange(3) == selected[:, None])
            )
            idx = np.where(update, redraw(), idx)
        yield np.stack(history)


def held_path(gen, family):
    if family not in FAMILIES:
        raise ValueError(family)
    values = np.array(
        [
            gen.choice([0.09, 0.12, 0.19, 0.23]),
            gen.choice([0.38, 0.42, 0.54, 0.59]),
            gen.choice([0.78, 0.81, 0.88, 0.91]),
        ]
    )
    slots = gen.permutation(3)
    bounds = [0, *(np.arange(50, 300, 50) + gen.integers(-10, 11, 5)), 300]
    out = np.empty((300, 3))
    for segment, (start, end) in enumerate(itertools.pairwise(bounds)):
        if segment:
            if family == "coupled" or (family == "break" and segment < 3):
                # A derangement in three arms, chosen with either orientation.
                slots = np.roll(slots, gen.choice([-1, 1]))
            else:
                arm = gen.integers(3)
                slots[arm] = (slots[arm] + gen.integers(1, 3)) % 3
        out[start:end] = values[slots]
    return out


@dataclass(frozen=True)
class Panel:
    labels: tuple
    mu: np.ndarray
    outcomes: np.ndarray

    def stream(self):
        return Query(self.outcomes)


class Query:
    def __init__(self, table):
        self._table = table
        self.used = 0

    def __call__(self, actions):
        idx = np.asarray(actions)
        if (
            self.used >= len(self._table)
            or idx.shape != (self._table.shape[1],)
            or idx.dtype.kind not in "iu"
            or not ((idx >= 0) & (idx < 3)).all()
        ):
            raise ValueError("one valid decision per path and round")
        y = self._table[self.used, np.arange(len(idx)), idx].copy()
        self.used += 1
        return y


def panel(seed, public):
    if public:
        mu = np.repeat(np.repeat(np.asarray(PUBLIC), 1000, axis=1), 12, axis=0)
        labels = tuple(f"public{i + 1}" for i in range(2) for _ in range(12))
    else:
        labels = tuple(f for f in FAMILIES for _ in range(64))
        schedule = rng(seed, 4)
        mu = np.stack([held_path(schedule, f) for f in labels])
    mu = np.ascontiguousarray(mu.transpose(1, 0, 2))
    outcomes = (rng(seed, 5 if public else 6).random(mu.shape) < mu).astype(np.int64)
    return Panel(labels, mu, outcomes)


def diagnostic(seed, world):
    size = len(world.labels)
    query = world.stream()
    actions = rng(seed, 7).integers(3, size=(150, size))
    reward = np.stack([query(a) for a in actions])
    return np.stack([actions, reward], axis=-1)
