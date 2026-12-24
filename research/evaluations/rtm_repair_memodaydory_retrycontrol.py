"""Fixed-budget counterfactuals on sealed Dory CPU captures.

Each batch has its own choice among eight records. The same choice is used
across arms only in the paired random control. No extra timing is inferred.
"""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io


def distribution(change):
    """Exact counts by net gain -4..4, convolving one uniform pick per batch."""
    if change.shape != (4, 8) or not np.isin(change, (-1, 0, 1)).all():
        raise ValueError("Expected four blocks of eight single-answer differences")
    counts = np.array([1], dtype=np.int64)
    for row in change:
        counts = np.convolve(counts, np.bincount(row.astype(int) + 1, minlength=3))
    return counts


def compare(hits, chosen):
    if (
        hits.shape != (2, 4, 4, 8)
        or hits.dtype != np.bool_
        or chosen.shape != (4, 4)
        or chosen.dtype.kind not in "iu"
        or (chosen < 0).any()
        or (chosen >= 8).any()
    ):
        raise ValueError("Unrecognized retry grid or selected index")
    one, two = hits.astype(np.int64)
    change = two - one
    pick = np.take_along_axis(change, chosen[..., None], axis=2)
    delta = pick.sum((1, 2))
    first = one.sum((1, 2))
    full = two.sum((1, 2))
    hist = np.stack([distribution(d) for d in change])
    axis = np.arange(-4, 5)
    np.testing.assert_array_equal(hist.sum(1), 4096)
    # Independent explicit enumeration. A shared schedule preserves arm pairing.
    index = np.indices((8,) * 4).reshape(4, -1)
    gain = change[:, np.arange(4)[:, None], index].sum(1)
    np.testing.assert_array_equal(
        np.stack([np.bincount(row + 4, minlength=9) for row in gain]), hist
    )
    selected = first + delta
    random = first[:, None] + gain
    oracle = first + change.max(2).sum(1)
    minimum = first + change.min(2).sum(1)
    np.testing.assert_array_equal(oracle, random.max(1))
    np.testing.assert_array_equal(minimum, random.min(1))
    expected = first + (full - first) / 8
    np.testing.assert_array_equal(expected, random.mean(1))
    paired = random[3] - random[1:3]
    observed = selected[3] - selected[1:3]
    return {
        "first": first,
        "two": full,
        "selective": selected,
        "gainHistogram": hist,
        "expectedRandom": expected,
        "vsRandom": selected - expected,
        "bestPossible": oracle,
        "worstPossible": minimum,
        "avoidableMisses": oracle - selected,
        "fixedTwoShortfallEvenWithOracle": np.maximum(0, full - oracle),
        "randomTiesOrBeats": (hist * (axis >= delta[:, None])).sum(1),
        "rtmMinusDirect": observed,
        "randomPairTiesOrBeats": (paired >= observed[:, None]).sum(1),
    }


def report(folder, digest):
    from rtm_repair_memodaydory_adaptive import draws
    from rtm_repair_memodaydory_adaptivescore import report as score

    result = score(folder, digest)
    raw = io.load(folder / "adaptive.json", digest)
    flip, layout, _ = draws()
    truth = (layout % 2) == flip[layout // 4]
    out = compare((raw["scores"] > 0) == truth, raw["pick"])
    np.testing.assert_array_equal(
        np.stack([out[key] for key in ("first", "two", "selective")]), result["hits"]
    )
    return {
        "source": digest,
        "arms": ["base", "directX", "directZ", "rtm"],
        "schedules": 4096,
        "layout": "Paired uniform retry schedules, one choice per block. Gain bins -4 to 4. Tie counts include exact equality. Paired contrasts refer to direct X, Z. Only counterfactual counts, no timing.",
        **{k: v.tolist() for k, v in out.items()},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), allow_nan=False, sort_keys=True
        )
    )
