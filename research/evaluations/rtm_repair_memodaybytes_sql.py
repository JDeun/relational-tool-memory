"""Commit a reversible change to each selected worker-local receipt pair."""

import numpy as np
from rtm_repair_memodaydefer_front import Front as ReceiptFront
from rtm_repair_memodayfresh_front import _indices

_UPDATES = tuple(
    f"UPDATE {table} SET delivered = ? WHERE notice = ? AND account = ? AND delivered = ?"
    for table in ("archive", "second_receipt", "recheck")
)


class Front(ReceiptFront):
    """Keep the inherited in-memory database read-only outside each transaction."""

    def __init__(self, public, ep):
        super().__init__(public, ep)
        # Freeze both versions, including the optional reply. Flipping A and
        # its reply together preserves the decision to correct a coupled B.
        original = np.stack((*ep["received"], ep["checked"])).astype(np.int8)
        sums = np.asarray(ep["offers"], dtype=np.int8).sum(axis=-1)
        opposite = original.copy()
        opposite[:2] = sums - original[:2]
        opposite[2] = np.where(self._available, sums[0] - original[2], -1)
        self._days = (original, opposite)
        self._stage = np.zeros((256, 32), dtype=np.uint8)

    def set_damage(self, ids, orders, damaged):
        """Commit one flip or restoration per key and return the changed row count."""
        ids = _indices(ids, 256)
        accounts = _indices(orders, 128) // 4
        if ids.size != accounts.size or not isinstance(damaged, (bool, np.bool_)):
            raise ValueError("Expected paired requests and a Boolean damage switch")
        if not ids.size:
            return 0
        stage = 0 if damaged else 1
        keys = list(zip(ids.tolist(), accounts.tolist(), strict=True))
        if len(set(keys)) != len(keys) or np.any(self._stage[ids, accounts] != stage):
            raise ValueError(
                "Each notice and account requires one flip followed by one restoration"
            )

        old, new = self._days[stage], self._days[1 - stage]
        expected = 2 * len(keys) + int(self._available[ids, accounts].sum())
        start = self.db.total_changes
        self.db.execute("PRAGMA query_only = OFF")
        try:
            with self.db:
                for k, query in enumerate(_UPDATES):
                    rows = [
                        (int(new[k, i, j]), i, j, int(old[k, i, j]))
                        for i, j in keys
                        if old[k, i, j] >= 0
                    ]
                    if rows and self.db.executemany(query, rows).rowcount != len(rows):
                        raise RuntimeError("Missing or unexpectedly modified receipt")
                if self.db.total_changes - start != expected:
                    raise RuntimeError("Unexpected number of SQL updates")
        finally:
            self.db.execute("PRAGMA query_only = ON")
        self._stage[ids, accounts] = stage + 1
        return expected
