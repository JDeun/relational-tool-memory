"""Analyze sealed Bridge phase records without loading targets or model code."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = (0, 2, 3)
PHASES = ("baseline", "before42", "after42", "selected", "gathered", "tail", "returned")
FIELDS = ("rows", "ns", "rss", "peak")
SHAPES = {
    "phase": (3, 8, 7, 4),
    "strong": (12, 8, 8),
    "sent": (12, 8, 8),
    "ns": (3, 12, 8),
    "baseline": (3, 12, 8),
    "peak": (3, 12, 8),
}


def _validate(raw):
    for name, shape in SHAPES.items():
        x = raw.get(name)
        dtype = np.bool_ if name in ("strong", "sent") else np.int64
        if type(x) is not np.ndarray or x.shape != shape or x.dtype != dtype:
            raise ValueError(f"Invalid {name}")
    if (
        (raw["ns"] <= 0).any()
        or (raw["baseline"] <= 0).any()
        or (raw["peak"] < raw["baseline"]).any()
    ):
        raise ValueError("Inconsistent primary measurements")
    strong, sent = raw["strong"], raw["sent"]
    if (
        strong[0].any()
        or sent[0].any()
        or not np.array_equal(strong[2], strong[3])
        or not np.array_equal(sent[2], sent[3])
        or (strong & sent).any()
        or (sent & ~strong[:, :, np.arange(8) ^ 1]).any()
    ):
        raise ValueError("Inconsistent early decisions")
    return (~(strong | sent)).sum(axis=2)


def _batch(samples, keep):
    visited = {}
    previous_ns = previous_peak = 0
    for name, row in zip(PHASES, samples.tolist(), strict=True):
        if (name == "gathered" and keep in (0, 8)) or (name == "tail" and keep == 0):
            if row != [-1] * 4:
                raise ValueError(f"Unexpected {name} checkpoint")
            continue
        rows, ns, rss, peak = row
        n = 8 if name in ("baseline", "before42", "after42") else keep
        if rows != n or ns < 0 or rss <= 0 or peak <= 0:
            raise ValueError(f"Invalid {name} checkpoint")
        if not visited:
            if ns != 0:
                raise ValueError("Expected zero baseline time")
        elif ns < previous_ns or peak < previous_peak:
            raise ValueError("Decreasing clock or high-water mark")
        previous_ns, previous_peak = ns, peak
        visited[name] = row
    elapsed = {name: row[1] for name, row in visited.items()}
    high = {name: row[3] for name, row in visited.items()}
    total = elapsed["returned"]
    if total <= 0:
        raise ValueError("Expected positive duration")
    cut = elapsed["after42"]
    start = "gathered" if "gathered" in visited else "selected"
    tail = elapsed.get("tail", elapsed[start]) - elapsed[start]
    first = next(name for name, peak in high.items() if peak == high["returned"])
    return {
        "kept": keep,
        "elapsedNs": elapsed,
        "rssBytes": {name: row[2] for name, row in visited.items()},
        "peakBytes": high,
        "peakFirstObserved": first,
        "prefixThrough42Ns": cut,
        "prefixShare": cut / total,
        "post42Ns": total - cut,
        "post42Share": (total - cut) / total,
        "selectionNs": elapsed["selected"] - cut,
        "gatherNs": elapsed[start] - elapsed["selected"],
        "suffixNs": tail,
        "suffixShare": tail / total,
        "cleanupNs": total - elapsed.get("tail", elapsed[start]),
        "maxPost42PeakSavingBytes": high["returned"] - high["after42"],
        "maxSuffixPeakSavingBytes": high["returned"] - high[start] if keep else 0,
    }


def _summary(batches):
    total = sum(b["elapsedNs"]["returned"] for b in batches)
    peak = max(b["peakBytes"]["returned"] for b in batches)
    cut = max(b["peakBytes"]["after42"] for b in batches)
    # Use maxima across independent processes, never the sum of their peaks.
    floor = max(
        b["peakBytes"]["returned"] - b["maxSuffixPeakSavingBytes"] for b in batches
    )
    extra = max(
        max(0, b["peakBytes"]["returned"] - b["rssBytes"]["baseline"]) for b in batches
    )
    extra_cut = max(
        max(0, b["peakBytes"]["after42"] - b["rssBytes"]["baseline"]) for b in batches
    )
    amounts = {
        key: sum(b[key] for b in batches)
        for key in (
            "kept",
            "prefixThrough42Ns",
            "post42Ns",
            "selectionNs",
            "gatherNs",
            "suffixNs",
            "cleanupNs",
        )
    }
    return {
        **amounts,
        "totalNs": total,
        "prefixShare": amounts["prefixThrough42Ns"] / total,
        "post42Share": amounts["post42Ns"] / total,
        "suffixShare": amounts["suffixNs"] / total,
        "peakBytes": peak,
        "extraBytes": extra,
        "peakFirstObservedCounts": {
            label: sum(b["peakFirstObserved"] == label for b in batches)
            for label in PHASES
        },
        "maxPost42TimeSavingNs": amounts["post42Ns"],
        "maxSuffixTimeSavingNs": amounts["suffixNs"],
        "maxPost42PeakSavingBytes": peak - cut,
        "maxPost42PeakSavingShare": (peak - cut) / peak,
        "maxPost42ExtraSavingBytes": extra - extra_cut,
        "maxSuffixPeakSavingBytes": peak - floor,
    }


def _primary(raw, arm):
    times, peaks, starts = (raw[k][:, arm].tolist() for k in ("ns", "peak", "baseline"))
    return {
        "totalNs": [sum(t) for t in times],
        "peakBytes": [max(p) for p in peaks],
        "baselineBytes": [max(s) for s in starts],
        "extraBytes": [
            max(p - b for p, b in zip(peak, start, strict=True))
            for peak, start in zip(peaks, starts, strict=True)
        ],
    }


def evaluate(raw):
    """Compare diagnostic worker observations with three primary repetitions."""
    remaining = _validate(raw)
    primary = [_primary(raw, j) for j in range(12)]
    profiles = {}
    for arm, data in zip(ARMS, raw["phase"], strict=True):
        batches = [
            _batch(samples, int(n))
            for samples, n in zip(data, remaining[arm], strict=True)
        ]
        summary = _summary(batches)
        differences = {
            k: [summary[k] - v for v in primary[arm][k]]
            for k in ("totalNs", "peakBytes", "extraBytes")
        }
        profiles[str(arm)] = {
            "batches": batches,
            "summary": summary,
            "profileMinusPrimary": differences,
        }
    savings = {
        str(other): {
            key: [
                a - b for a, b in zip(primary[other][key], primary[2][key], strict=True)
            ]
            for key in ("totalNs", "peakBytes", "extraBytes")
        }
        for other in (0, 3)
    }
    return {
        "phaseOrder": list(PHASES),
        "profiles": profiles,
        "primaryByArm": primary,
        "primarySavingsOf2Against": savings,
        "interpretation": [
            "Profile times include earlier sampling overhead and end at suffix return before scalar assembly.",
            "Prefix includes layer 42. Suffix runs after selection and any dense gather through the final margin.",
            "Post-42 bounds assume an unchanged prefix. Suffix bounds keep selection and gather intact.",
            "These are best-case savings within the measured diagnostic pass only.",
            "RSS is a current estimate. Peak location is the first checkpoint observing the final process high-water mark.",
            "Primary savings are comparator minus learned for each repetition. Profile differences are not sampling overhead alone.",
        ],
    }


def report(folder, seal=None):
    """Verify the archive digest and, when supplied, the sealed manifest digest."""
    manifest = (folder / "bridge.json").read_bytes()
    if seal is not None and hashlib.sha256(manifest).hexdigest() != seal:
        raise ValueError("Unexpected bridge manifest")
    expected = json.loads(manifest)["raw"]
    with (folder / "bridge.npz").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected bridge archive")
        file.seek(0)
        with np.load(file, allow_pickle=False) as data:
            if not SHAPES.keys() <= set(data.files):
                raise ValueError("Missing diagnostic arrays")
            return evaluate({k: data[k] for k in SHAPES})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seal", help="Expected SHA-256 of bridge.json")
    args = parser.parse_args(argv)
    print(
        json.dumps(
            report(args.folder, args.seal),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
