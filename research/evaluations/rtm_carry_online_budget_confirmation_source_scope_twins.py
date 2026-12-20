"""R5747. Blinded scope twins with a target-only policy exception."""

from functools import lru_cache
from itertools import product
from random import Random

import rtm_carry_online_budget_confirmation_source_scope_tools as scope

EPISODES = 4096
descriptors = scope.descriptors


@lru_cache(maxsize=1)
def _schedule():
    rows = list(product(range(64), range(4), range(2), range(4), range(2)))
    Random("rtm/5747/scope/twins").shuffle(rows)
    return tuple(rows)


def layout(i):
    """Expose only the sentinel capability and active context axis."""
    i = scope._index(i, EPISODES)
    return _schedule()[i][1:3]


class Provider(scope.Provider):
    """Reuse the original history and alert, independently guarding C and T."""

    def _request(self, i, action):
        if self._outcomes != (action == "targets"):
            raise PermissionError("Request outside the active phase")
        i = scope._index(i, EPISODES)
        if (i, action) in self._seen:
            raise ValueError("Duplicate request")
        self._seen.add((i, action))
        # Keep the historical four-field contract for the inherited operations.
        return _schedule()[i][:4]

    def probe(self, i, index):
        index = scope._index(index, 4)
        if index not in (2, 3):
            raise ValueError("Only C and T can be probed")
        bits, s, axis, cause = self._request(i, f"probe-{index}")
        _, probes, targets = descriptors(s, axis)
        if index == 2:
            row, toggle = probes[2], scope._CHANGES[cause][2]
        else:
            row, toggle = targets[0], scope._CHANGES[cause][3] ^ _schedule()[i][4]
        return scope._execute(row, bits, toggle, f"probe-{i}-{index}")

    def targets(self, i):
        bits, s, axis, cause = self._request(i, "targets")
        toggle = scope._CHANGES[cause][3] ^ _schedule()[i][4]
        outputs = tuple(
            scope._execute(row, bits, toggle, f"target-{i}-{j}", target=True)
            for j, row in enumerate(descriptors(s, axis)[2])
        )
        self._acquired.add(i)
        return outputs

    def reveal(self, i):
        i = scope._index(i, EPISODES)
        if i not in self._acquired:
            raise PermissionError("Both targets are required before revealing scope")
        return _schedule()[i][3:]
