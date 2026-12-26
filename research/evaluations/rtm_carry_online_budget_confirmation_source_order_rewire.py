"""Four-stage pipelines with independent changes of sentinel and target links."""

from itertools import product

import rtm_carry_online_budget_confirmation_source_order_four as base


def worlds():
    """Keep each base row together with its four sentinel/target flips."""
    return tuple(
        (*row, flip_s, flip_t)
        for row, flip_s, flip_t in product(base.worlds(), range(2), range(2))
    )


def _current(world, endpoint):
    """Choose a sentinel or target order, preserving unmodified endpoints."""
    _, _, z, s, t, mode, flip_s, flip_t = world
    if mode == 2 and endpoint in (1 + (s ^ flip_s), 3 + (t ^ flip_t)):
        return base.ORDERS[z]
    return base._order(world[:6], endpoint, now=False)


class Provider(base.Provider):
    """Expose the base observations and guard requests by phase and action."""

    def __init__(self, *, outcomes=False):
        if not isinstance(outcomes, bool):
            raise TypeError("outcomes must be boolean")
        self._worlds = worlds()
        self._outcomes = outcomes
        self._seen = set()

    def history(self, i):
        old_world = self._request(i, "history")[:6]
        ch = base.CH[0]
        old = tuple(base._combined(old_world, j, ch) for j in range(5))
        return (*old, base._combined(old_world, 0, ch, now=True))

    def probe(self, i, peer, pair):
        peer = base.provider._index(peer, 2)
        pair = base.provider._index(pair, len(base.PAIRS))
        world = self._request(i, "probe", peer, pair)
        return base.probe(_current(world, 1 + peer), base.CH[1], pair)[1]

    def targets(self, i):
        world = self._request(i, "targets")
        text = "|".join(base.parts(base.CH[2]))
        return tuple(base.apply(_current(world, j), text) for j in (3, 4))
