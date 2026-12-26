"""Independent, post-seal CPU verification of the paired Dory study."""

import json
import sys
from pathlib import Path

import numpy as np

DIRECT = (1, 2, 4, 5)
EXPECTED = {
    "registration": "179bbbb33a5687e5c906c0c54970b9df3cf00e5f",
    "fit": "f2e3fcaf8bdff7f22bed2c4fcfa138a341298513b3429afc7fbe4c039f1bff85",
    "checkpoint": "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
    "inputs": "aaaf493035fa6040ff17e16b4d44da9edcb38dc0eb014781d6caa27bc0f3331a",
    "arms": ["base", "directX", "directZ", "rtm", "strongX", "strongZ", "strongRTM"],
    "seeds": [976001, 976002],
    "backend": "cpu",
    "threads": 6,
    "loops": 1,
}


def _validate(raw):
    for field, shape in (
        ("ns", (7, 8)),
        ("baseline", (7, 8)),
        ("peak", (7, 8)),
        ("lengths", (8, 8)),
    ):
        if field == "lengths" and field not in raw:
            continue
        x = raw[field]
        if x.shape != shape or x.dtype != np.int64 or x.min() <= 0:
            raise ValueError(f"Invalid paired capture {field}")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Peak RSS fell below its starting value")
    scores = raw["scores"]
    if (
        scores.shape != (7, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid paired margins")
    order = np.tile(np.arange(7), (8, 1))
    rng = np.random.default_rng(EXPECTED["seeds"][1])
    for row in order:
        rng.shuffle(row)
    if raw["order"].dtype.kind not in "iu":
        raise ValueError("Expected integer arm order")
    np.testing.assert_array_equal(raw["order"], order)


def _decisions(raw):
    rng = np.random.default_rng(EXPECTED["seeds"][0])
    invariant = np.arange(8) // 4
    rng.shuffle(invariant)
    flipped = rng.integers(2, size=16).reshape(8, 2)
    layout = np.arange(32)
    rng.shuffle(layout)
    for key, value in (
        ("constant", invariant),
        ("flip", flipped),
        ("layout", layout.reshape(8, 4)),
    ):
        if key in raw:
            np.testing.assert_array_equal(raw[key], value)

    counts = np.zeros((7, 2, 2), np.int64)
    both, same, corrected, harmed, half, full = np.zeros((6, 7, 2), np.int64)
    margins = raw["scores"].reshape(7, 32, 2)
    for pos, code in enumerate(layout):
        ctx, rem = divmod(int(code), 4)
        kind, lang = divmod(rem, 2)
        if kind:
            truth = np.repeat(invariant[ctx] == 0, 2)
        else:
            truth = np.arange(2) == flipped[ctx, kind]
        pair = margins[:, pos].astype(float)
        response = pair > 0
        right = response == truth
        prior = right[[0, 1, 2, 3, 1, 2, 3]]
        counts[:, kind, lang] += right.sum(1)
        both[:, kind] += right.all(1)
        same[:, kind] += response[:, 0] == response[:, 1]
        corrected[:, kind] += (right & ~prior).sum(1)
        harmed[:, kind] += (prior & ~right).sum(1)
        # Subtract half or all the common margin in double precision.
        mid = (pair[:, 0:1] + pair[:, 1:2]) * 0.5
        half[:, kind] += ((pair > mid * 0.5) == truth).sum(1)
        full[:, kind] += ((pair > mid) == truth).sum(1)
    return {
        "hits": counts.sum((1, 2)),
        "byType": counts.sum(2),
        "language": counts.sum(1),
        "typeLanguage": counts,
        "corrected": corrected,
        "harmed": harmed,
        "both": both,
        "same": same,
        "halfHits": half.sum(1),
        "fullHits": full.sum(1),
        "halfType": half,
        "fullType": full,
    }


def _resources(raw, hits):
    times = [sorted(map(int, row)) for row in raw["ns"]]
    total = [sum(row) for row in times]
    peak = [max(map(int, row)) for row in raw["peak"]]
    extra = [
        max(int(p) - int(b) for p, b in zip(x, y, strict=True))
        for x, y in zip(raw["peak"], raw["baseline"], strict=True)
    ]
    seconds = np.array(total, dtype=float) / 1e9
    metrics = {
        "seconds": seconds,
        "meanSeconds": seconds / 8,
        "medianSeconds": np.array([(row[3] + row[4]) / 2e9 for row in times]),
        "minSeconds": np.array([row[0] / 1e9 for row in times]),
        "maxSeconds": np.array([row[-1] / 1e9 for row in times]),
        "perCorrect": np.divide(seconds, hits, out=np.full(7, np.nan), where=hits > 0),
        "peakMiB": np.array(peak) / 2**20,
        "extraMiB": np.array(extra) / 2**20,
    }
    # Among equally accurate arms, comparing positive per-hit times is
    # equivalent to comparing integer ns. Resolve exact ties by arm index.
    best = min(DIRECT, key=lambda j: (-int(hits[j]), total[j], j))
    within_time = bool(
        hits[6]
        and hits[best]
        and 100 * total[6] * int(hits[best]) <= 105 * total[best] * int(hits[6])
    )
    within_peak = 100 * peak[6] <= 105 * peak[best]
    return metrics, best, within_time, within_peak


def check(raw, score):
    """Reconstruct all decisions and compare to the already saved score card."""
    _validate(raw)
    expected = _decisions(raw)
    hits, counts = expected["hits"], expected["byType"]
    times, best, fast, small = _resources(raw, hits)
    expected.update(times)
    improved = counts[6, 0] >= counts[3, 0] + 2 and counts[6, 1] >= counts[3, 1] - 1
    more = all(hits[6] > hits[j] for j in (0, *DIRECT))
    half = any(expected["halfHits"][j] >= hits[6] for j in DIRECT)
    full = any(expected["fullHits"][j] >= hits[6] for j in DIRECT)
    gates = {
        "bestDirect": best,
        "improved": bool(improved),
        "moreCorrect": more,
        "timeOK": fast,
        "memoryOK": small,
        "cost": fast and small,
        "superior": bool(improved and more and fast and small),
        "halfCaught": half,
        "fullCaught": full,
        "caughtByDirect": half or full,
    }
    expected.update(gates)
    if set(score) != set(expected):
        raise ValueError("Unexpected paired score fields")
    for name, value in expected.items():
        actual = np.asarray(score[name], dtype=float if name == "perCorrect" else None)
        reference = np.asarray(value)
        if actual.shape != reference.shape or actual.dtype.kind != reference.dtype.kind:
            raise ValueError(f"Invalid summary type for {name}")
        if name == "perCorrect":
            np.testing.assert_array_equal(np.isnan(actual), hits == 0)
            actual = actual[hits > 0]
            reference = reference[hits > 0]
        if name in ("peakMiB", "extraMiB"):
            np.testing.assert_array_equal(actual, reference)
        elif reference.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, reference, atol=1e-12, rtol=1e-12, equal_nan=False
            )
        else:
            np.testing.assert_array_equal(actual, reference)
    return {
        "reproduced": True,
        "peakBytes": raw["peak"].max(1).tolist(),
        "extraBytes": (raw["peak"] - raw["baseline"]).max(1).tolist(),
        "wallNs": [sum(map(int, row)) for row in raw["ns"]],
        **gates,
    }


def report(folder, digest):
    import rtm_regex_alert as io

    path = folder / "pair.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in EXPECTED.items()):
        raise ValueError("Inconsistent paired study registration or capture provenance")
    summary = json.loads((folder / "scores.json").read_text())
    return check(raw, summary)


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
