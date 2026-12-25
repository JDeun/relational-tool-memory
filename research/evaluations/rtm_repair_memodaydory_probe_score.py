"""Score fixed physical rows, omitting whole tools rather than batches."""

import numpy as np

NON_DIRECT = {"write", "reverse", "reapply", "legacy"}
REQUIRED = NON_DIRECT | {"erase", "full", "31individual", "virtual"}


def _array(x, dtype, shape=(8, 8)):
    if not isinstance(x, np.ndarray) or x.dtype != dtype or x.shape != shape:
        raise ValueError(f"Expected {dtype} array of shape {shape}")


def _compare(good, write, mask):
    return {
        "hits": int((good & mask).sum()),
        "writeGains": int((write & ~good & mask).sum()),
        "writeLosses": int((~write & good & mask).sum()),
    }


def summarize(bits, y, layout, trust, moved):
    """Compare every supplied direct arm, including any additional controls."""
    _array(y, np.bool_)
    _array(moved, np.bool_)
    _array(layout, np.int64, (8, 4))
    _array(trust, np.float64, (8, 4))
    if not np.array_equal(np.sort(layout.ravel()), np.arange(32)):
        raise ValueError("Expected each pair exactly once")
    if not np.isin(trust, (0.0, 0.5, 1.0)).all():
        raise ValueError("Unexpected trust value")
    if not isinstance(bits, dict) or not REQUIRED.issubset(bits):
        raise ValueError("Missing required predictions")
    for key, value in bits.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Expected named arms")
        _array(value, np.bool_)
    for a, b in (("erase", "31individual"), ("reapply", "write")):
        if not np.array_equal(bits[a], bits[b]):
            raise ValueError(f"Restoration mismatch between {a} and {b}")

    slot = layout.repeat(2, axis=1)
    tool = slot // 4
    good = {name: value == y for name, value in bits.items()}
    write = good["write"]
    arms = {}
    for name, hit in good.items():
        by_tool = np.bincount(tool[hit], minlength=8)
        arms[name] = {
            **_compare(hit, write, True),
            "both": int(hit.reshape(32, 2).all(axis=1).sum()),
            "scenarioHits": by_tool.tolist(),
            "omissionHits": (hit.sum() - by_tool).tolist(),
        }

    direct = sorted(bits.keys() - NON_DIRECT)
    same = (y[:, ::2] == y[:, 1::2]).repeat(2, axis=1)
    masks = {
        **{f"tool{i}": tool == i for i in range(8)},
        "success": slot % 4 < 2,
        "property": slot % 4 >= 2,
        "en": slot % 2 == 0,
        "ko": slot % 2 == 1,
        **{f"trust{v}": (trust == v).repeat(2, axis=1) for v in (0, 0.5, 1)},
        "active": moved,
        "inactive": ~moved,
        "same": same,
        "opposite": ~same,
    }
    groups = {
        key: {
            "rows": int(mask.sum()),
            "writeHits": int((mask & write).sum()),
            "direct": {k: _compare(good[k], write, mask) for k in direct},
        }
        for key, mask in masks.items()
    }
    full_gap = arms["write"]["hits"] - max(
        arms[k]["hits"] for k in (*direct, "reverse", "legacy")
    )
    gaps = [
        hits - max(arms[k]["omissionHits"][i] for k in direct)
        for i, hits in enumerate(arms["write"]["omissionHits"])
    ]
    changed = int((bits["write"] != bits["31individual"]).sum())
    return {
        "arms": arms,
        "direct": direct,
        "groups": groups,
        "changed": changed,
        "fullGap": full_gap,
        "omissionGaps": gaps,
        "passed": changed > 0 and full_gap > 0 and min(gaps) > 0,
    }
