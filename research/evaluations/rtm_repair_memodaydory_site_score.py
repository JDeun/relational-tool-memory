"""Post-seal training diagnostics across all 52 physical Dory outputs."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_site_fit import crossfit


def _load(folder, seal, expected):
    path = folder / "sites.json"
    if io.sha(path) != seal:
        raise ValueError("Unrecognized training manifest")
    info = json.loads(path.read_text())
    torch = info.pop("torch", None)
    digest = info.pop("raw", None)
    if (
        not isinstance(torch, str)
        or not torch.strip()
        or info != expected
        or digest != io.sha(path.with_suffix(".npz"))
    ):
        raise ValueError("Unexpected training metadata or archive")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        if len(set(f.files)) != len(f.files):
            raise ValueError("Duplicate archive entries")
        raw = dict(f)
    return raw, dict(expected, torch=torch, raw=digest, seal=seal)


def validate(raw, width=3072):
    shapes = {
        "states": (9, 52, 8, width),
        "margin": (9, 8),
        "profile_margin": (9, 8),
        "ns": (9, 53),
        "peak": (9, 53),
        "baseline": (9,),
        "lengths": (9, 8),
        "briefLengths": (9, 8),
    }
    if set(raw) != set(shapes):
        raise ValueError("Unexpected site fields")
    for key, shape in shapes.items():
        value = raw[key]
        real = key in ("states", "margin", "profile_margin")
        if (
            not isinstance(value, np.ndarray)
            or value.shape != shape
            or value.dtype != (np.float32 if real else np.int64)
            or not np.isfinite(value).all()
            or (not real and (value <= 0).any())
        ):
            raise ValueError(f"Invalid {key}")
    if (
        (np.diff(raw["ns"], axis=1) <= 0).any()
        or (np.diff(raw["peak"], axis=1) < 0).any()
        or (raw["peak"][:, 0] < raw["baseline"]).any()
    ):
        raise ValueError("Invalid cumulative time or high-water marks")
    if (raw["briefLengths"] > raw["lengths"]).any():
        raise ValueError("Compact input longer than source")
    # Numerical equality alone does not distinguish signed zeros.
    checks = {
        "profileMatchesCapture": raw["margin"].tobytes()
        == raw["profile_margin"].tobytes(),
        "repeat": {
            key: raw[key][0].tobytes() == raw[key][-1].tobytes()
            for key in ("states", "margin", "profile_margin", "lengths", "briefLengths")
        },
    }
    if not checks["profileMatchesCapture"] or not all(checks["repeat"].values()):
        raise ValueError(f"Site parity failed before fitting: {checks}")
    return checks


def _order(layout):
    if (
        not isinstance(layout, np.ndarray)
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Expected a permutation of all 32 pair slots")
    # Physical batches mix scenarios. Keep each pair intact and sort by the
    # original slot (scenario * 4 + question * 2 + language) before fitting.
    pairs = np.argsort(layout.ravel())
    return (2 * pairs[:, None] + np.arange(2)).reshape(8, 8)


def _resources(raw, j):
    peak = raw["peak"][:8, j]
    return {
        "ns": sum(map(int, raw["ns"][:8, j])),
        "peakBytes": int(peak.max()),
        "extraBytes": int((peak - raw["baseline"][:8]).max()),
    }


def _counts(bits, truth):
    by_scenario = (bits == truth).sum(axis=1)
    return {"correct": int(by_scenario.sum()), "byScenario": by_scenario.tolist()}


def _rank(sites):
    eligible = [
        row
        for row in sites
        if row["layer"] < 42
        and row["relation"]["correct"] >= 24
        and row["savingUpperBound"]["peakBytes"] > 0
        and row["savingUpperBound"]["extraBytes"] > 0
    ]
    eligible.sort(
        key=lambda row: (
            -row["relation"]["correct"],
            -row["answer"]["correct"],
            row["layer"],
        )
    )
    return [row["layer"] for row in eligible]


def score(raw, yes, layout, *, width=3072):
    checks = validate(raw, width)
    order = _order(layout)
    if not isinstance(yes, np.ndarray) or yes.shape != (8, 8) or yes.dtype != np.bool_:
        raise ValueError("Expected training answers in physical order")
    y = yes.ravel()[order]
    same = y[:, ::2] == y[:, 1::2]
    base = raw["margin"][:8].ravel()[order] > 0
    full = _resources(raw, 52)
    sites = []
    for j in range(52):
        h = raw["states"][:8, j].reshape(64, width)[order]
        a, r, _ = crossfit(h, y)
        if not np.isfinite(a).all() or not np.isfinite(r).all():
            raise ArithmeticError("Nonfinite out-of-fold scores")
        prefix = _resources(raw, j)
        sites.append(
            {
                "layer": j,
                "answer": _counts(a > 0, y),
                "relation": _counts(r > 0, same),
                "prefix": prefix,
                "savingUpperBound": {k: full[k] - prefix[k] for k in full},
            }
        )
    ranked = _rank(sites)
    lengths = raw["briefLengths"][:8]
    return {
        "scope": "Training A only. Bounds relative to full unmodified execution.",
        "checks": checks,
        "scenarioRows": order.tolist(),
        "tokens": sum(map(int, lengths.ravel())),
        "paddedTokens": 8 * sum(map(int, lengths.max(axis=1))),
        "base": _counts(base, y),
        "full": full,
        "sites": sites,
        "rankedCandidates": ranked,
        "passed": bool(ranked),
    }


def audit(folder, seal):
    from rtm_repair_memodaydory_site_run import expected

    raw, meta = _load(folder, seal, expected())
    validate(raw)
    from rtm_repair_memodaydory_slope_prepare import SEEDS, design, targets

    yes = targets(SEEDS[0])[0].reshape(8, 8)
    layout = design(SEEDS[0])[1]
    return {"manifest": meta, **score(raw, yes, layout)}


if __name__ == "__main__":
    report = audit(Path(sys.argv[1]), sys.argv[2])
    print(json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")))
