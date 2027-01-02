"""Four simultaneous slots, reversible interventions and delayed paired observations."""

import json
from typing import NamedTuple

import numpy as np

SEEDS = range(73101001, 73101009)
TRAIN = np.array([(0.0, 0.0), (0.0, 0.12), (0.12, 0.0), (0.08, 0.04)])
TEST = np.array(
    [
        (0.0, 0.0),
        (0.0, 0.15),
        (0.18, 0.0),
        (0.12, 0.07),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.16, 0.09),
    ]
)
T = 8


class World(NamedTuple):
    direction: np.ndarray
    sign: np.ndarray
    source: np.ndarray
    link: np.ndarray
    sensor: np.ndarray
    force: np.ndarray
    action: np.ndarray
    arrival: np.ndarray
    task: np.ndarray
    side: np.ndarray


class Record(NamedTuple):
    action: np.ndarray
    arrived: np.ndarray
    left: np.ndarray
    right: np.ndarray


class Facts(NamedTuple):
    result: np.ndarray
    side: np.ndarray
    reading: np.ndarray


def signs(rng, shape):
    return 1 - 2 * rng.integers(2, size=shape)


def draw(rng, n, mode=None):
    shape = (n, T + 1, 4)
    prior = signs(rng, (n, 1, 1)) * np.where(rng.random((n, 1, 4)) < 0.1, -1, 1)
    rates = (
        TRAIN[rng.integers(len(TRAIN), size=n)]
        if mode is None
        else np.tile(TEST[mode], (n, 1))
    )
    shared = rng.random((n, T + 1, 1)) < rates[:, 0, None, None]
    local = rng.random(shape) < rates[:, 1, None, None]
    sign = prior * np.cumprod(np.where(shared ^ local, -1, 1), axis=1)
    late = np.arange(T + 1)[None, :, None] >= 4
    error = np.where(late & (mode == 4), 0.35, 0.10)
    strength = np.where(late & (mode == 5), 0.30, 0.90 if mode == 6 else 0.75)
    link = sign * np.where(rng.random(shape) < (1 - strength) / 2, -1, 1)
    sensor = np.where(rng.random(shape) < error, -1, 1)
    action = rng.choice(4, size=(n, T, 4), p=[0.5, 0.2, 0.2, 0.1])
    due = np.arange(1, T + 1)[None, :, None] + rng.choice(
        [0, 2, 5, 99], size=action.shape, p=[0.35, 0.25, 0.2, 0.2]
    )
    return World(
        rng.integers(1, 4, n),
        sign,
        signs(rng, shape),
        link,
        sensor,
        signs(rng, action.shape),
        action,
        np.where(due <= T, due, 0),
        rng.integers(3, size=(n, 4)),
        rng.integers(2, size=(n, 4)),
    )


def execute(direction, source, link, operation, force=None):
    # Different commands on the same event leave its exogenous variables unchanged.
    x = np.where(direction == 2, source * link, source)
    y = np.where(direction == 2, source, source * link)
    x = np.where(operation == 1, -x if force is None else force, x)
    y = np.where(operation == 2, -y if force is None else force, y)
    x = np.where((direction == 2) & (operation != 1), y * link, x)
    y = np.where((direction == 1) & (operation != 2), x * link, y)
    return np.stack((x, y), -1)


def record(world, action=None, cut=T):
    if action is None:
        action = world.action
    now = np.arange(1, T + 1)[None, :, None]
    active = now <= cut
    due = np.where(action == 0, world.arrival, now)
    arrival = np.where((due <= cut) & active, due, 0)
    pair = execute(
        world.direction[:, None, None],
        world.source[:, :T],
        world.link[:, :T],
        action,
        world.force,
    )
    x, y = pair[..., 0], pair[..., 1]
    sensor = world.sensor[:, :T]
    left = np.where(action == 0, x, np.where(action == 3, 0, world.force))
    right = np.where(action == 0, y, sensor * np.where(action == 1, y, x))
    return Record(
        np.where(active, action, -1),
        arrival,
        np.where(arrival > 0, left, 0),
        np.where(arrival > 0, right, 0),
    )


def query(world):
    pair = execute(
        world.direction[:, None], world.source[:, T], world.link[:, T], world.task
    )
    obs = (
        np.take_along_axis(pair, world.side[:, :, None], axis=2)[:, :, 0]
        * world.sensor[:, T]
    )
    return Facts(pair, world.side, obs)


def audit(world):
    op = world.action
    data = record(world)
    assert np.all(data.left[data.arrived == 0] == 0) and np.all(
        data.right[data.arrived == 0] == 0
    )
    assert np.all(data.left[op == 3] == 0)
    d = world.direction[:, None, None]
    base = execute(d, world.source, world.link, 0)
    for k in (1, 2):
        i = op == k
        chosen = np.where(
            d == k, world.force * world.link[:, :T], base[:, :T, :, 2 - k]
        )
        assert np.array_equal(data.right[i], (chosen * world.sensor[:, :T])[i])
        assert np.array_equal(data.left[i], world.force[i])
    good = (op == 0) & (data.arrived != 0)
    assert np.array_equal(data.left[good] * data.right[good], world.link[:, :T][good])
    test = query(world)
    delta = test.result != base[:, T]
    follow = world.direction[:, None] == world.task
    assert np.array_equal(delta[:, :, 0], (world.task == 1) | follow)
    assert np.array_equal(delta[:, :, 1], (world.task == 2) | follow)
    assert np.array_equal(execute(d, world.source, world.link, 0), base)
    return [
        *(np.bincount(op.ravel(), minlength=4).tolist()),
        int(good.sum()),
        int(follow.sum()),
        *(test.result > 0).sum((0, 1)).tolist(),
        int((test.result[:, :, 0] == test.result[:, :, 1]).sum()),
    ]


def study(seeds=SEEDS):
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        out.append([audit(draw(rng, 128, i)) for i in range(len(TEST))])
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
