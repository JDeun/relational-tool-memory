"""Run exactly one extra diagnostic per method, stream quartet and time step."""

import sqlite3
from contextlib import closing
from operator import index

import numpy as np
from rtm_repair_memodayflow_store import _schedule
from rtm_repair_memodaytree_store import _PROBE, _install


def collect(panel, plan, seed, streams, length, switch, low, high, *, methods=3):
    """Return third receipts in stream-major order, with -1 on unselected rows."""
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
        raise ValueError("Each method must select one stream per quartet and time")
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

    if methods not in (1, 3):
        raise ValueError("Expected only gain or all three allocations")
    selected = selected[:methods]
    extra = np.full((methods, n), -1, dtype=np.int64)
    count = 0
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, seed, a, h)
        # A shared choice across methods still costs a separate physical read.
        for method, row in zip(*np.nonzero(selected), strict=True):
            args = int(fork[row]), int(row), int(sku[row])
            ((day,),) = db.execute(_PROBE, args).fetchall()
            if day not in range(4):
                raise ValueError("Invalid diagnostic receipt")
            extra[method, row] = day
            count += 1
    if count != methods * n // 4 or not np.array_equal(extra >= 0, selected):
        raise AssertionError("The diagnostic read budget was violated")
    return extra
