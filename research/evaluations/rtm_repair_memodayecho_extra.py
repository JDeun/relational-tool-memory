"""R8498. One third diagnostic per quartet, with an unobserved stale response."""

import sqlite3
from contextlib import closing
from operator import index

import numpy as np
from rtm_repair_memodayflow_store import _schedule
from rtm_repair_memodaytree_store import _install

_PROBE = """
SELECT CASE
           WHEN ? = 1 THEN h.archived
           WHEN h.archived != h.original AND ((c.flags >> h.sku) & 1) = 1
               THEN h.archived
           ELSE CASE c.provider
               WHEN 0 THEN h.p0 WHEN 1 THEN h.p1 WHEN 2 THEN h.p2 WHEN 3 THEN h.p3
           END
       END
FROM history AS h JOIN current_account AS c ON c.store = h.store
WHERE c.fork = ? AND h.store = ? AND h.sku = ? AND h.sku BETWEEN 0 AND 3
"""


def collect(panel, plan, seed, streams, length, switch, low, high, *, replay=None):
    """Return a single stream-major receipt vector, with -1 outside the budget."""
    seed, streams, length = map(index, (seed, streams, length))
    if streams < 4 or streams % 4 or length < 1:
        raise ValueError("Expected complete groups of four streams")
    if not all(0 <= p <= 1 for p in (switch, low, high)):
        raise ValueError("Invalid transition or retention probability")
    n = streams * length
    selected, sku = np.asarray(plan["selected"]), np.asarray(plan["sku"])
    if (
        selected.dtype.kind != "b"
        or selected.shape != (3, n)
        or not (selected.reshape(3, streams // 4, 4, length).sum(axis=2) == 1).all()
    ):
        raise ValueError("Each plan must select one stream per quartet and time")
    a, h = np.asarray(panel["a"]), np.asarray(panel["h"])
    probes, receipts = np.asarray(panel["probes"]), np.asarray(panel["receipts"])
    if (
        a.shape != (n, 4, 8)
        or h.shape != (n, 8)
        or probes.shape != (n, 2)
        or receipts.shape != (n, 2)
        or sku.shape != (n,)
        or sku.dtype != np.int64
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (a, h, probes, receipts, sku)
        )
        or (probes[:, 0] == probes[:, 1]).any()
        or (probes == sku[:, None]).any()
    ):
        raise ValueError("Expected valid histories and three distinct diagnostic SKUs")
    fork, item, korean = _schedule(seed, streams, length, switch, low, high)
    np.testing.assert_array_equal(panel["item"], item)
    np.testing.assert_array_equal(panel["korean"], korean)

    # Draw on the entire panel so selecting an account cannot shift another draw.
    stale = (
        np.random.default_rng(seed + 2).random(n) < 0.5
        if replay is None
        else replay(seed, streams, length)
    )
    if stale.shape != (n,) or stale.dtype.kind != "b":
        raise ValueError("Expected a boolean source mask")
    extra = np.full((1, n), -1, dtype=np.int64)
    reads = 0
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, seed, a, h)
        for row in np.flatnonzero(selected[0]):
            args = int(stale[row]), int(fork[row]), int(row), int(sku[row])
            ((day,),) = db.execute(_PROBE, args).fetchall()
            if day not in range(4):
                raise ValueError("Invalid diagnostic receipt")
            extra[0, row] = day
            reads += 1
    if reads != n // 4 or not np.array_equal(extra >= 0, selected[:1]):
        raise AssertionError("Invalid extra diagnostic count")
    return extra


def evaluate(data, base):
    public = data.read(base)
    extra = collect(data.panel(public), public, *data.TEST)
    return {
        "run": base + 1,
        "registration": data.REG,
        "sources": [data.PINS[base]],
        "sqlite": sqlite3.sqlite_version,
        "layout": "One receipt per selected order under gain allocation. A stale read returns the archived day. All unselected positions are -1.",
    }, {"extra": extra}


def report():
    import rtm_repair_memodayecho_data as data

    return evaluate(data, 8497)


if __name__ == "__main__":
    import rtm_repair_memodayecho_data as data

    data.io.save(data.file(8498, "extra"), *report())
