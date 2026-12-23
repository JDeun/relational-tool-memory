"""CPU history store with an optional pair of exact per-address sums."""

import numpy as np


def _pairs(records, first, second):
    """Check both possible orders without arithmetic on identity codes."""
    a, b = records[..., 0], records[..., 1]
    return (((a == first) & (b == second)) | ((a == second) & (b == first))).all()


def _actions(values, shape):
    if values.dtype != np.int8 or values.shape != shape or not _pairs(values, 0, 1):
        raise ValueError("Expected complementary int8 actions for every key pair")


class Store:
    """Retain the original records and optionally cache all-time and last-eight sums."""

    __slots__ = ("_actions", "_keys", "_route", "_sums")

    def __init__(self, route, keys, actions, incremental):
        route, keys, actions = map(np.asarray, (route, keys, actions))
        if (
            route.dtype != np.int32
            or route.shape != (32, 2)
            or (route[:, 0] == route[:, 1]).any()
        ):
            raise ValueError("Expected two distinct int32 identities per address")
        if (
            keys.dtype != np.int32
            or keys.ndim != 3
            or keys.shape[0] < 8
            or keys.shape[1:] != (32, 2)
            or not _pairs(keys, route[:, 0], route[:, 1])
        ):
            raise ValueError("History keys do not match the address identities")
        _actions(actions, keys.shape)
        self._route = route.copy()
        self._keys = keys.copy()
        self._actions = actions.copy()
        self._sums = self._scan() if incremental else None

    def _scan(self):
        # Subtract in stored order, then orient each difference to the route.
        delta = self._actions[..., 1] - self._actions[..., 0]
        signed = np.where(self._keys[..., 1] == self._route[:, 1], delta, -delta)
        return np.stack(
            (signed.sum(0, dtype=np.int64), signed[-8:].sum(0, dtype=np.int64))
        )

    def update(self, rows, addresses, values):
        """Replace distinct cells in stored key order. Validate before committing."""
        rows, addresses, values = map(np.asarray, (rows, addresses, values))
        if (
            rows.ndim != 1
            or addresses.shape != rows.shape
            or rows.dtype.kind not in "iu"
            or addresses.dtype.kind not in "iu"
        ):
            raise ValueError("Expected aligned integer row and address vectors")
        _actions(values, (rows.size, 2))
        cells = np.ravel_multi_index((rows, addresses), self._actions.shape[:2])
        if cells.size > 1 and np.unique(cells).size != cells.size:
            raise ValueError("Repeated history cell")

        sums = self._sums
        if sums is not None:
            sums = sums.copy()
            # Complementarity makes the difference change by twice the last bit.
            delta = 2 * (values[:, 1] - self._actions[rows, addresses, 1])
            aligned = self._keys[rows, addresses, 1] == self._route[addresses, 1]
            signed = np.where(aligned, delta, -delta)
            recent = rows >= len(self._actions) - 8
            # Distinct cells can still contribute to the same address.
            np.add.at(sums[0], addresses, signed)
            np.add.at(sums[1], addresses[recent], signed[recent])
        self._actions[rows, addresses] = values
        self._sums = sums

    def totals(self):
        """Return signed int64 totals in all-time, last-eight order."""
        return self._scan() if self._sums is None else self._sums.copy()

    def storage(self):
        """Bytes of retained NumPy buffers, excluding temporaries and object headers."""
        return (
            self._route.nbytes
            + self._keys.nbytes
            + self._actions.nbytes
            + (0 if self._sums is None else self._sums.nbytes)
        )
