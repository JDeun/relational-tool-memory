"""Compare CPU implementations only after both raw archives are sealed."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_compactrun import EXPECTED, schedule
from rtm_repair_memodaydory_paircheck import EXPECTED as PRIOR


def summary(raw, original):
    eq = np.testing.assert_array_equal
    eq(schedule(), raw["order"])
    lengths = raw["lengths"]
    eq(lengths, original["lengths"])
    width = int(raw["width"])
    if lengths.shape != (8, 8) or width != lengths.max() or lengths.min() < 1:
        raise ValueError("Invalid padding geometry")
    prefix = raw["shared"]
    if (
        prefix.shape != (8, 4)
        or (prefix < 0).any()
        or (prefix >= lengths.reshape(8, 4, 2).min(-1)).any()
    ):
        raise ValueError("Shared an answer position")
    full = np.full(8, width * 8)
    used = lengths.sum(-1)
    expected = np.stack(
        [
            np.stack((full, full, used, full), -1),
            np.stack((full, 8 * lengths.max(-1), used, used - prefix.sum(-1)), -1),
        ]
    )
    eq(raw["counts"], np.broadcast_to(expected[:, None], (2, 4, 8, 4)))
    scores = raw["scores"]
    reference = original["scores"][:4]
    if (
        scores.shape != (2, 4, 8, 4, 2)
        or reference.shape != scores.shape[1:]
        or not np.isfinite(scores).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Invalid prefill scores")
    previous = np.stack([reference, scores[0]])
    max_error = np.max(abs(scores.astype(float) - previous), axis=(2, 3, 4))
    flips = ((scores > 0) != (previous > 0)).sum((2, 3, 4))
    matched = ((max_error <= 0.002) & (flips == 0)).all(0)
    ns, peak, base = (raw[k] for k in ("ns", "peak", "baseline"))
    if (
        any(
            x.dtype != np.int64 or x.shape != (2, 4, 8) or x.min() < 1
            for x in (ns, peak, base)
        )
        or (peak < base).any()
    ):
        raise ValueError("Invalid raw resource counters")
    totals = ns.sum(-1)
    extra = (peak - base).max(-1)
    if (extra[0] <= 0).any():
        raise ValueError("No measurable standard RSS increment")
    peak = peak.max(-1)
    kept = (
        matched
        & (10 * totals[1] <= 9 * totals[0])
        & (10 * extra[1] <= 9 * extra[0])
        & (peak[1] <= peak[0])
    )
    return {
        "seconds": totals / 1e9,
        "medianMs": np.median(ns, -1) / 1e6,
        "minMs": ns.min(-1) / 1e6,
        "maxMs": ns.max(-1) / 1e6,
        "peakMiB": peak / 2**20,
        "extraMiB": extra / 2**20,
        "timeSavedPct": 100 * (1 - totals[1] / totals[0]),
        "extraSavedPct": 100 * (1 - extra[1] / extra[0]),
        "same": matched,
        "kept": kept,
        "maxError": max_error,
        "flips": flips,
        "positions": expected.sum(1),
    }


def archives(folder, digest, prior, prior_sha):
    def load(root, key, sha, meta):
        path = root / (key + ".json")
        data = io.load(path, sha)
        actual = json.loads(path.read_text())
        if any(actual.get(k) != v for k, v in meta.items()):
            raise ValueError("Inconsistent provenance")
        return data

    return load(folder, "compact", digest, EXPECTED), load(
        prior, "pair", prior_sha, PRIOR
    )


def report(folder, digest, prior, prior_sha, verify=False):
    raw, previous = archives(folder, digest, prior, prior_sha)
    if verify:
        from rtm_repair_memodaydory_compactcheck import check

        saved = json.loads((folder / "scores.json").read_text())
        if saved["sources"] != [digest, prior_sha]:
            raise ValueError("Different score sources")
        return check(
            raw, previous, {k: np.asarray(v) for k, v in saved["metrics"].items()}
        )
    return {
        "sources": [digest, prior_sha],
        "arms": EXPECTED["arms"],
        "layout": "Resource rows standard and compact. Error rows standard minus original and compact minus standard. Counts full, trimmed, valid, projected.",
        "metrics": {k: v.tolist() for k, v in summary(raw, previous).items()},
    }


if __name__ == "__main__":
    if len(sys.argv) != 6 or sys.argv[1] not in ("score", "verify"):
        raise SystemExit("score|verify FOLDER SHA PRIOR PRIOR_SHA")
    print(
        json.dumps(
            report(
                Path(sys.argv[2]),
                sys.argv[3],
                Path(sys.argv[4]),
                sys.argv[5],
                sys.argv[1] == "verify",
            ),
            sort_keys=True,
            allow_nan=False,
        )
    )
