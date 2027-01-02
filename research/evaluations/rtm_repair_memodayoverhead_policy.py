"""R8820. Pair timed four-request outcomes and costs by wording template."""

import numpy as np
import rtm_repair_memodayoverhead_data as data
import rtm_repair_memodaypush_data as push
import rtm_repair_memodayserve_data as serve

SOURCES = (8765, 8766, 8768, 8815, 8816, 8818)


def _groups(raw, target, locker):
    """Return one measured pair and comparator per contrast and template."""
    if locker:
        # Use simultaneous arrivals only. Omit off and both explicit arms.
        pred, wall, counters = (raw[k][1] for k in ("pred", "wallMs", "mJ"))
        n = 6
        comparisons = [[4, 0], [4, 2]]
    else:
        pred, wall, counters = (raw[k] for k in ("timedPred", "wallMs", "mJ"))
        n = 4
        comparisons = [[3, 0], [3, 1], [3, 2]]

    for values, shape in ((pred, (n, 64, 4)), (target, (64, 4))):
        if (
            values.shape != shape
            or values.dtype.kind not in "iu"
            or ((values < 0) | (values > 7)).any()
        ):
            raise ValueError("Invalid timed predictions or targets")
    if wall.shape != (n, 64) or not np.isfinite(wall).all() or (wall <= 0).any():
        raise ValueError("Expected a positive time per four-request batch")
    if counters.shape != (n, 8, 2) or counters.dtype.kind not in "iuf":
        raise ValueError("Expected two energy readings per eight policies")

    hits = (pred == target).reshape(n, 8, 8, 4).sum((2, 3), dtype=np.int64)
    elapsed = wall.reshape(n, 8, 8).sum(-1, dtype=np.float64)
    before, after = np.moveaxis(counters.astype(np.float64), -1, 0)
    valid = np.isfinite(before) & np.isfinite(after) & (before >= 0) & (after > before)
    valid[0] = False
    energy = np.full((n, 8), -1.0)
    energy[valid] = (after[valid] - before[valid]) / 1000
    return {
        "hits": hits[comparisons],
        "wall": elapsed[comparisons],
        "energy": energy[comparisons],
    }


def report():
    locker_target = serve.read(8768)["target"]
    room_target = push.read(8818)["target"]
    rows = []
    for model in range(2):
        locker = _groups(serve.read(8765 + model), locker_target, True)
        room = _groups(push.read(8815 + model), room_target, False)
        rows.append({key: np.concatenate((locker[key], room[key])) for key in locker})
    return {
        "run": 8820,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in SOURCES],
        "seed": data.SEED,
        "layout": (
            "Locker direct/copy, room direct/copy/push by model, method (pair then comparator), "
            "and template. Eight four-request batches per template. Hits, elapsed ms and "
            "device joules, with -1 for CPU direct or invalid counters. Overhead in ms per batch."
        ),
    }, {
        **{key: np.stack([row[key] for row in rows], axis=1) for key in rows[0]},
        "overhead": np.array([0.0, 25.0, 100.0, 500.0]),
        "draws": np.random.default_rng(data.SEED).integers(8, size=(4096, 8)),
    }


if __name__ == "__main__":
    data.io.save(data.file(8820, "policy"), *report())
