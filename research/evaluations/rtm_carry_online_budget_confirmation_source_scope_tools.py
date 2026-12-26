"""R5743. Blind scope probes and separately acquired parser outcomes."""

from functools import lru_cache
from itertools import product
from numbers import Integral
from random import Random

import rtm_function_worlds as native

EPISODES = 2048
_CHANGES = ((0, 0, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0), (1, 1, 1, 1))


def _index(value, size):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 <= value < size
    ):
        raise ValueError("Invalid scope index")
    return int(value)


@lru_cache(maxsize=1)
def _schedule():
    rows = list(product(range(64), range(4), range(2), range(4)))
    Random("rtm/5743/scope/trajectory").shuffle(rows)
    return tuple(rows)


def layout(i):
    """Expose only sentinel capability and changing context dimension."""
    i = _index(i, EPISODES)
    return _schedule()[i][1:3]


def descriptors(s, axis):
    """List public history, probe and target inputs in role order."""
    s = _index(s, 4)
    axis = _index(axis, 2)
    roles = tuple((s + offset) % 4 for offset in range(4))
    changing = (1 - axis, axis)
    other = (axis, 1 - axis)
    defaults = tuple(native.descriptor(k, 0, 0, 1) for k in roles)
    probes = tuple(native.descriptor(k, *changing, 1) for k in roles[:3])
    references = tuple(native.descriptor(k, *other, 1) for k in roles[:2])
    targets = (
        native.descriptor(roles[3], *changing, 1),
        native.descriptor(roles[3], 1, 1, 1),
    )
    return defaults + probes + references, probes, targets


def _execute(row, bits, toggle, marker, *, target=False):
    capability = native.capability(row)
    a, b = row[4:6]
    strict = ((bits >> capability) & 1) ^ (a & (bits >> 4)) ^ (b & (bits >> 5))
    result = native.native_result(row, bool(strict ^ toggle), marker, target=target)
    if type(result) is not int or result not in (0, 1):
        raise ValueError("Expected a binary parser result")
    return result


class Provider:
    """Expose only observed rejection bits, with two distinct probes per episode."""

    def __init__(self, outcomes=False):
        if not isinstance(outcomes, bool):
            raise TypeError("outcomes must be boolean")
        self._outcomes = outcomes
        self._seen = set()
        self._probes = {}
        self._acquired = set()

    def _request(self, i, action):
        if self._outcomes != (action == "targets"):
            raise PermissionError("Request outside the active phase")
        i = _index(i, EPISODES)
        if (i, action) in self._seen:
            raise ValueError("Duplicate request")
        self._seen.add((i, action))
        return _schedule()[i]

    def history(self, i):
        bits, s, axis, _ = self._request(i, "history")
        rows, _, _ = descriptors(s, axis)
        return tuple(
            _execute(row, bits, 0, f"history-{i}-{j}") for j, row in enumerate(rows)
        )

    def alert(self, i):
        bits, s, axis, _ = self._request(i, "alert")
        row = descriptors(s, axis)[1][0]
        return _execute(row, bits, 1, f"alert-{i}")

    def probe(self, i, index):
        i = _index(i, EPISODES)
        index = _index(index, 3)
        if self._outcomes:
            raise PermissionError("Request outside the active phase")
        used = self._probes.setdefault(i, set())
        if index in used or len(used) >= 2:
            raise ValueError("Only two distinct probes per episode are allowed")
        used.add(index)
        bits, s, axis, mechanism = _schedule()[i]
        row = descriptors(s, axis)[1][index]
        return _execute(row, bits, _CHANGES[mechanism][index], f"probe-{i}-{index}")

    def targets(self, i):
        bits, s, axis, mechanism = self._request(i, "targets")
        rows = descriptors(s, axis)[2]
        outputs = tuple(
            _execute(row, bits, _CHANGES[mechanism][3], f"target-{i}-{j}", target=True)
            for j, row in enumerate(rows)
        )
        self._acquired.add(i)
        return outputs

    def reveal(self, i):
        i = _index(i, EPISODES)
        if i not in self._acquired:
            raise PermissionError("Both targets are required before revealing scope")
        return _schedule()[i][3]
