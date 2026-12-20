"""Local text transformation histories, sentinel interventions, and outcomes."""

from itertools import product
from numbers import Integral

import rtm_carry_online_budget_confirmation_source_order_native as native

CH = {"train": ("A", "B", "C"), "test": ("7", "9", "k")}


def worlds(split):
    """Build the design in product order, withholding adjacent x,y for testing."""
    if split not in CH:
        raise ValueError("expected train or test")
    return tuple(
        (x, y, z, s, t, mode)
        for x, y, z, s, t, mode in product(
            range(6), range(6), range(6), range(2), range(2), range(3)
        )
        if len({x, y, z}) == 3 and ((y - x) % 6 in (1, 5)) == (split == "test")
    )


def _order(world, endpoint, *, now):
    x, y, z, s, t, mode = world
    linked = endpoint in (0, 1 + s, 3 + t)
    if now and (mode == 1 and endpoint == 0 or mode == 2 and linked):
        return native.ORDERS[z]
    return native.ORDERS[x if linked else y]


def _combined(world, endpoint, ch, *, now=False):
    order = _order(world, endpoint, now=now)
    return native.apply(order, "|".join(native.parts(ch)))


def _index(value, size):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 <= value < size
    ):
        raise ValueError("invalid request index")
    return int(value)


class Provider:
    """Expose only final strings and allow each request once per instance."""

    def __init__(self, split, *, outcomes=False):
        if not isinstance(outcomes, bool):
            raise TypeError("outcomes must be boolean")
        self._worlds = worlds(split)
        self._chars = CH[split]
        self._outcomes = outcomes
        self._seen = set()

    def _request(self, i, action, *args):
        if self._outcomes != (action == "targets"):
            raise PermissionError("request outside the active phase")
        i = _index(i, len(self._worlds))
        key = (i, action, *args)
        if key in self._seen:
            raise ValueError("duplicate request")
        self._seen.add(key)
        return self._worlds[i]

    def history(self, i):
        world = self._request(i, "history")
        ch = self._chars[0]
        old = tuple(_combined(world, j, ch) for j in range(5))
        return (*old, _combined(world, 0, ch, now=True))

    def probe(self, i, peer, pair):
        peer = _index(peer, 2)
        pair = _index(pair, 3)
        world = self._request(i, "probe", peer, pair)
        order = _order(world, 1 + peer, now=True)
        return native.probe(order, self._chars[1], pair)[1]

    def targets(self, i):
        world = self._request(i, "targets")
        return tuple(_combined(world, j, self._chars[2], now=True) for j in (3, 4))


def train_pairs():
    """Acquire unlabeled old and new strings for both sentinels on shared changes."""
    ch = CH["train"][0]
    return tuple(
        (
            _combined(world, 0, ch),
            _combined(world, j, ch),
            _combined(world, 0, ch, now=True),
            _combined(world, j, ch, now=True),
        )
        for world in worlds("train")
        if world[-1] == 2
        for j in (1, 2)
    )
