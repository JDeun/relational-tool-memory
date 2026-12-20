"""R5717 histories and withheld target calls under partial linkage."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_rewire as rewire

base = rewire.base
CH = ("3", "6", "9")
LAMBDAS = (0.0, 0.4, 0.7, 1.0)
SEED = 571700
BLOCKS_PER_RATE = 256
LENGTH = 64
PAST = 32


def _orders():
    index = {order: i for i, order in enumerate(base.ORDERS)}
    neighbors = []
    shifted = []
    for order in base.ORDERS:
        adjacent = []
        for j in range(3):
            other = list(order)
            other[j], other[j + 1] = other[j + 1], other[j]
            adjacent.append(index[tuple(other)])
        neighbors.append((*adjacent, index[order[::-1]]))
        shifted.append(index[order[2:] + order[:2]])
    return np.asarray(neighbors), np.asarray(shifted)


def _draw(rng, rates, length):
    """Draw one full array per field in order, even for deterministic coupling."""
    neighbors, shifted = _orders()
    shape = (len(rates), length)
    x = rng.integers(24, size=shape)
    y = neighbors[x, rng.integers(4, size=shape)]
    z = shifted[x]
    s = rng.integers(2, size=shape)
    t = rng.integers(2, size=shape)
    mode = rng.integers(3, size=shape)
    flip_s = rng.integers(2, size=shape)
    coupled = rng.random(size=shape) < rates[:, None]
    independent = rng.integers(2, size=shape)
    flip_t = np.where(coupled, flip_s, independent)
    return np.stack((x, y, z, s, t, mode, flip_s, flip_t), axis=-1)


def worlds():
    """Generate rows in coupling, block, then offset order."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    return _draw(rng, np.repeat(LAMBDAS, BLOCKS_PER_RATE), LENGTH)


class Provider:
    """Permit retrospective labels during observation and reserve new labels."""

    def __init__(self, *, outcomes=False):
        if not isinstance(outcomes, bool):
            raise TypeError("outcomes must be boolean")
        self._worlds = worlds().reshape(-1, 8)
        self._outcomes = outcomes
        self._seen = set()

    def _request(self, i, action, *args):
        i = base.provider._index(i, len(self._worlds))
        held_out = action == "targets" and i % LENGTH >= PAST
        if self._outcomes != held_out:
            raise PermissionError("request outside the active phase")
        key = (i, action, *args)
        if key in self._seen:
            raise ValueError("duplicate request")
        self._seen.add(key)
        return self._worlds[i]

    def history(self, i):
        old_world = self._request(i, "history")[:6]
        old = tuple(base._combined(old_world, j, CH[0]) for j in range(5))
        return (*old, base._combined(old_world, 0, CH[0], now=True))

    def probe(self, i, peer, pair):
        peer = base.provider._index(peer, 2)
        pair = base.provider._index(pair, len(base.PAIRS))
        world = self._request(i, "probe", peer, pair)
        return base.probe(rewire._current(world, 1 + peer), CH[1], pair)[1]

    def targets(self, i):
        world = self._request(i, "targets")
        text = "|".join(base.parts(CH[2]))
        return tuple(base.apply(rewire._current(world, j), text) for j in (3, 4))
