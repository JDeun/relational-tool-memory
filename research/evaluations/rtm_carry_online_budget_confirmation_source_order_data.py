"""R5702. Build co-change examples from real pre/post transformation outputs."""

import itertools

import numpy as np
import rtm_carry_online_budget_confirmation_source_frontier as source
import rtm_carry_online_budget_confirmation_source_order_provider as provider

native, check = provider.native, source.check
REG = "e5ba5797e7438deb46f34a3ac949afdba01bfdf4"
DEST = check.ROOT / "rtm-autoresearch-5702-confirmation-source-order_data.json"
RAW = DEST.with_suffix(".npz")
CODES = np.array(
    [
        [int(order.index(a) < order.index(b)) for a, b in native.PAIRS]
        for order in native.ORDERS
    ],
    np.int8,
)
CAT = np.array(list(itertools.product(range(6), repeat=2)))
CATALOG = CODES[CAT]


def decode(ch, output):
    if not isinstance(output, str):
        raise TypeError("Expected a string")
    value = native.decode(ch, output.split("|"))
    if value not in map(tuple, CODES):
        raise ValueError("Invalid precedence cycle")
    return value


def examples(log, ch):
    if not log:
        raise ValueError("No training pairs")
    readings = np.array([[decode(ch, s) for s in row] for row in log], np.int8)
    if readings.shape != (len(log), 4, 3):
        raise ValueError("Expected both tools before and after change")
    changed = (readings[:, 0] != readings[:, 2]).any(1)
    if not changed.all():
        raise ValueError("Calibration requires an observed anchor change")
    label = (readings[:, 1] != readings[:, 3]).any(1)
    matches = (readings[:, None, :2] == CATALOG).all((2, 3))
    np.testing.assert_array_equal(matches.sum(1), 1)
    idx = matches.argmax(1)
    counts = np.bincount(idx, minlength=len(CATALOG))
    hits = np.bincount(idx[label], minlength=len(CATALOG))
    used = counts > 0
    return {
        "strings": np.array(log),
        "readings": readings,
        "changed": label,
        "case": idx,
        "counts": counts,
        "hits": hits,
        "used": used,
        "catalog": CATALOG,
    }


def report():
    ch = provider.CH["train"][0]
    log = provider.train_pairs()
    raw = examples(log, ch)
    expected = ~np.isin((CAT[:, 1] - CAT[:, 0]) % 6, (1, 5))
    np.testing.assert_array_equal(raw["used"], expected)
    if len(log) != 576 or raw["changed"].sum() != 288:
        raise ValueError("Wrong calibration size")
    if not ((raw["hits"] == 0) | (raw["hits"] == raw["counts"])).all():
        raise ValueError("Nondeterministic co-change")
    doc = {
        "run": 5702,
        "registration": REG,
        "stages": native.STAGES,
        "pairs": native.PAIRS,
        "orders": native.ORDERS,
        "ch": ch,
        "rows": len(log),
        "nativeCalls": 4 * len(log),
        "positives": int(raw["changed"].sum()),
        "cases": int(raw["used"].sum()),
        "counts": raw["counts"].tolist(),
        "hits": raw["hits"].tolist(),
        "axes": {
            "strings": "example by old anchor, old sentinel, new anchor, new sentinel",
            "readings": "same plus three precedence bits",
            "changed": "whether sentinel changed",
            "catalog": "all ordered anchor/peer code pairs, not labels",
            "used": "has observed training row",
        },
    }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(), DEST, ("run", "registration", "stages", "pairs", "orders", "ch")
    )
