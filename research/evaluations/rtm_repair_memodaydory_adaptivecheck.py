"""Post-seal CPU replay of the adaptive Dory pilot and its four batch timings."""

import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("base", "directX", "directZ", "rtm")
EXPECTED = {
    "registration": "85298fa84b5c0afb8a62c3dc7ab66631e11b5a97",
    "checkpoint": "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be",
    "fit": "f2e3fcaf8bdff7f22bed2c4fcfa138a341298513b3429afc7fbe4c039f1bff85",
    "inputs": "54ce38dcd660863894bde209ac15acac46ece76ea9da79c67f1fb5944cfcf008",
    "arms": list(ARMS),
    "backend": "cpu",
    "threads": 6,
    "seed": 975801,
}


def _design(seed):
    """Rebuild the schedule and canonical (context, language, source) endpoints."""
    rng = np.random.default_rng(seed)
    positive = rng.integers(2, size=8)
    layout = np.arange(32).reshape(8, 4).T.copy()
    for context in range(8):
        rng.shuffle(layout[:, context])
    for row in layout:
        rng.shuffle(row)
    order = np.tile(np.arange(8), (4, 1))
    for row in order:
        rng.shuffle(row)
    answers = np.zeros((8, 2, 2), bool)
    answers[np.arange(8), :, positive] = True
    return layout, order, answers


def _validate(raw):
    for k in ("ns", "peak", "baseline", "scores", "pick", "extra", "repeat", "joint"):
        a = raw[k]
        shape = (
            (2, 4, 4, 8)
            if k == "scores"
            else (2, 4, 4)
            if k in ("ns", "peak", "baseline")
            else (4, 4)
        )
        dtype = np.float32 if k in ("scores", "repeat") else np.int64
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"Unexpected capture for {k}")
        if dtype == np.int64 and k != "pick" and a.min() < 1:
            raise ValueError(f"Nonpositive measurement for {k}")
    if (raw["peak"] < raw["baseline"]).any() or (raw["joint"] < raw["peak"][0]).any():
        raise ValueError("Inconsistent RSS counters")
    if "lengths" in raw:
        lengths = raw["lengths"]
        if (
            lengths.shape != (4, 8)
            or lengths.dtype.kind not in "iu"
            or lengths.min() < 1
        ):
            raise ValueError("Invalid token counts")


def _reconstruct(raw, layout):
    score = raw["scores"]
    # Restore canonical order before comparing language or individual outcomes.
    predictions = np.empty((3, 4, 32), bool)
    batch_ns = np.empty((3, 4, 4), np.int64)
    maximum = np.empty_like(batch_ns)
    extra_peak = np.empty_like(batch_ns)
    discrepancy = np.zeros(4)
    for arm, b in np.ndindex(4, 4):
        first, second = score[:, arm, b]
        j = min(range(8), key=lambda i: abs(float(first[i])))
        eq = np.testing.assert_array_equal
        eq(raw["pick"][arm, b], j)
        rerun = raw["repeat"][arm, b]
        eq(rerun > 0, second[j] > 0)
        discrepancy[arm] = max(discrepancy[arm], abs(float(rerun) - float(second[j])))
        selected = first.copy()
        selected[j] = rerun
        for policy, values in enumerate((first, second, selected)):
            predictions[policy, arm, layout[b]] = values > 0
            idx = (int(policy == 1), arm, b)
            elapsed = int(raw["ns"][idx])
            peak = raw["peak"][idx]
            if policy == 2:
                elapsed += int(raw["extra"][arm, b])
                peak = raw["joint"][arm, b]
            batch_ns[policy, arm, b] = elapsed
            maximum[policy, arm, b] = peak
            extra_peak[policy, arm, b] = peak - raw["baseline"][idx]
    return (
        predictions.reshape(3, 4, 8, 2, 2),
        batch_ns,
        maximum,
        extra_peak,
        discrepancy,
    )


def check(raw, summary):
    """Verify the score summary, then return JSON-ready paired and resource counts."""
    _validate(raw)
    layout, order, target = _design(EXPECTED["seed"])
    np.testing.assert_array_equal(raw["layout"], layout)
    np.testing.assert_array_equal(raw["order"], order)
    predicted, batches, peaks, extra, discrepancy = _reconstruct(raw, layout)
    correct = predicted == target
    language = correct.sum((2, 4))
    hits = language.sum(-1)
    total = batches.sum(-1)
    peak = peaks.max(-1)
    seconds = total / 1e9
    per = np.divide(seconds, hits, out=np.full_like(seconds, np.inf), where=hits > 0)
    kept = np.array(
        [
            hits[2, a] >= hits[1, a]
            and 10 * int(total[2, a]) <= 9 * int(total[1, a])
            and 100 * int(peak[2, a]) <= 101 * int(peak[1, a])
            for a in range(4)
        ]
    )
    wins = np.array(
        [
            hits[2, 3] > hits[2, a]
            and int(total[2, 3]) * int(hits[2, a]) <= int(total[2, a]) * int(hits[2, 3])
            for a in (1, 2)
        ]
    )
    expected = {
        "hits": hits,
        "seconds": seconds,
        "perCorrect": per,
        "peakMiB": peak / (1 << 20),
        "rerunPercentSaved": 100 * (total[1] - total[2]) / total[1],
        "kept": kept,
        "beatsDirect": wins,
        "rescued": (correct[2] & ~correct[0]).sum((1, 2, 3)),
        "harmed": (correct[0] & ~correct[2]).sum((1, 2, 3)),
        "internal": kept[3] & wins.all(),
    }
    if set(expected) != set(summary):
        raise ValueError("Unexpected score fields")
    for k, value in expected.items():
        actual = np.asarray(summary[k])
        if actual.shape != value.shape or actual.dtype.kind != value.dtype.kind:
            raise ValueError(f"Unexpected score type or dimensions for {k}")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, value, atol=1e-12, rtol=1e-12, equal_nan=False
            )
        else:
            np.testing.assert_array_equal(actual, value)

    ours, others = correct[:, 3:4], correct[:, :3]
    paired = np.stack(
        [
            z.sum((2, 3, 4))
            for z in (ours & others, ours & ~others, ~ours & others, ~ours & ~others)
        ],
        -1,
    )
    return {
        "reproduced": True,
        "policies": ["one", "two", "adaptive"],
        "arms": list(ARMS),
        "batchNs": batches.tolist(),
        "repeatNs": raw["extra"].tolist(),
        "medianBatchMs": (np.median(batches, -1) / 1e6).tolist(),
        "rangeBatchMs": (
            np.stack((batches.min(-1), batches.max(-1)), -1) / 1e6
        ).tolist(),
        "extraPeakMiB": (extra.max(-1) / (1 << 20)).tolist(),
        "repeatMarginMaxError": discrepancy.tolist(),
        "languages": ["English", "Korean"],
        "languageHits": language.tolist(),
        "pairedComparators": list(ARMS[:3]),
        "pairedOutcomes": ["both", "rtmOnly", "comparatorOnly", "neither"],
        "paired": paired.tolist(),
        "kept": kept.tolist(),
        "beatsDirect": wins.tolist(),
        "internal": bool(expected["internal"]),
    }


def report(folder, digest):
    import rtm_regex_alert as io

    path = folder / "adaptive.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in EXPECTED.items()):
        raise ValueError("Unexpected adaptive registration or provenance")
    summary = json.loads((folder / "scores.json").read_text())
    return check(raw, summary)


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
