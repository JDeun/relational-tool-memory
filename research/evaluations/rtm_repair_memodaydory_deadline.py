"""Post-seal deadline analysis via ordered arrival times of correct answers."""

import argparse
import json
from bisect import bisect_right
from collections.abc import Mapping
from itertools import product, zip_longest
from numbers import Integral
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "5af3ed77e0e3d15d0654b2d5b1d25a6bc1ac5097"
ROOT = io.ROOT / "rtm-dory2-deadline-5af3ed77e"
SCALES = (20, 21)
META = {
    "registration": REG,
    "scaleNumerators": list(SCALES),
    "denominator": 20,
    "axes": ["timeAllowance", "firstPath", "secondPath"],
    "batches": 3,
    "times": [19, 20, 21],
    "hits": [0, 1, 2],
}


def _arrivals(hits, times):
    return sorted(t for n, t in zip(hits, times, strict=True) for _ in range(n))


def _deficit(first, second, scale):
    # At the kth arrival in the second path, how many correct answers
    # are still outstanding on the first path, including tied arrivals?
    gap = 0
    for k, t in enumerate(second, 1):
        gap = max(gap, k - bisect_right(first, scale * t // 20))
    return gap


def _both(a, b):
    return [[_deficit(a, b, s), _deficit(b, a, s)] for s in SCALES]


def capture(folder):
    nine = list(product(META["times"], META["hits"]))
    data = np.asarray(list(product(nine, repeat=3)), dtype=np.int64)
    ticks, hits = data[:, :, 0], data[:, :, 1]
    arrivals = [
        _arrivals(h, t) for h, t in zip(hits.tolist(), ticks.tolist(), strict=True)
    ]
    gap = np.asarray(
        [[[_deficit(a, b, s) for b in arrivals] for a in arrivals] for s in SCALES],
        dtype=np.int64,
    )
    io.save(folder / "deadline.json", META, {"ticks": ticks, "hits": hits, "gap": gap})


def panel(hits, ns, peak, extra, candidate, direct):
    """Worst hit deficits from paths measured on the same independent batches."""
    if (
        not isinstance(hits, np.ndarray)
        or hits.ndim != 2
        or hits.shape[0] < 2
        or not hits.shape[1]
        or any(
            not isinstance(v, np.ndarray)
            or v.dtype != np.int64
            or v.shape != hits.shape
            for v in (hits, ns, peak, extra)
        )
        or (hits < 0).any()
        or (hits > 8).any()
        or (ns <= 0).any()
        or (peak <= 0).any()
        or (extra < 0).any()
        or (extra > peak).any()
    ):
        raise ValueError("Invalid batch data")
    if isinstance(direct, (Mapping, bytes, bytearray, set, frozenset)):
        raise ValueError("Expected ordered paths")  # noqa: TRY004
    try:
        indices = (candidate, *direct)
    except TypeError as e:
        raise ValueError("Expected path sequence") from e
    if (
        len(indices) < 2
        or any(
            not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(hits)
            for i in indices
        )
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Expected distinct valid path indices")
    c, *controls = map(int, indices)
    ranks = {i: _arrivals(hits[i].tolist(), ns[i].tolist()) for i in (c, *controls)}
    maxima = [
        (max(x), max(y)) for x, y in zip(peak.tolist(), extra.tolist(), strict=True)
    ]
    total, added = maxima[c]
    groups = {"open": [], "peak": [], "extra": [], "both": [], "both105": []}
    for i in controls:
        a, b = maxima[i]
        for name, ok in zip(
            groups,
            (
                True,
                a <= total,
                b <= added,
                a <= total and b <= added,
                max(20 * a - 21 * total, 20 * b - 21 * added) <= 0,
            ),
            strict=True,
        ):
            if ok:
                groups[name].append(i)

    result = {}
    for name, eligible in groups.items():
        envelope = [
            min(v for v in row if v is not None)
            for row in zip_longest(*(ranks[i] for i in eligible))
        ]
        single = []
        for i in eligible:
            one, slack = _both(ranks[c], ranks[i])
            single.append([i, *one, *slack])
        deficit = _both(ranks[c], envelope) if eligible else None
        if eligible:
            for j, (a, b) in enumerate(deficit):
                if a != max(row[1 + 2 * j] for row in single) or b > min(
                    row[2 + 2 * j] for row in single
                ):
                    raise ArithmeticError("Envelope cannot be weaker than a member")
        result[name] = {"eligible": eligible, "deficit": deficit, "single": single}
    return result


def _verified(*args):
    from rtm_repair_memodaydory_deadlinecheck import check_panel

    result = panel(*args)
    if check_panel(*args, result) is not True:
        raise ArithmeticError("Failed deadline check")
    return result


def grid(folder, seal):
    from rtm_repair_memodaydory_deadlinecheck import check_grid

    path = folder / "deadline.json"
    raw = io.load(path, seal)
    if {k: v for k, v in json.loads(path.read_text()).items() if k != "raw"} != META:
        raise ValueError("Invalid registered metadata")
    verified = check_grid(raw)
    normal, slack = raw["gap"]
    if (slack > normal).any() or np.diag(normal).any():
        raise ArithmeticError("Invalid time relaxation")
    # The best direct path can depend on the deadline.
    times = np.array([[2, 4], [2, 5], [3, 4]], np.int64)
    ones = np.ones_like(times)
    example = _verified(ones, times, ones, ones, 0, (1, 2))["open"]
    return {
        "registration": REG,
        "seal": seal,
        **verified,
        "profiles": len(normal),
        "orderedPairs": normal.size,
        "smallerDeficit": int((slack < normal).sum()),
        "closedDeficit": int(((slack == 0) & (normal > 0)).sum()),
        "crossing": [int(((x > 0) & (x.T > 0)).sum()) for x in raw["gap"]],
        "example": example,
    }


def _slices(hits, ns, peak, extra, candidate, direct):
    rows = []
    for omit in (None, *range(hits.shape[1])):
        use = [i for i in range(hits.shape[1]) if i != omit]
        args = [a[:, use] for a in (hits, ns, peak, extra)]
        rows.append(
            {
                "omitted": omit,
                "direct": _verified(*args, candidate, direct),
                "references": _verified(*args, candidate, (0, 8))["open"]["single"],
            }
        )
    return rows


def physical(folder, seal, grid_seal):
    check, detail = [
        json.loads((folder / f"{name}.json").read_text())
        for name in ("check", "detail")
    ]
    if (
        check.get("seal") != seal
        or check.get("reproduced") is not True
        or detail.get("seal") != seal
    ):
        raise ValueError(
            "Complete primary scoring, independent verification and detail first"
        )
    if grid(ROOT, grid_seal) != json.loads((ROOT / "grid.json").read_text()):
        raise ValueError("Missing verified grid")
    from rtm_repair_memodaydory_formula_score import CANDIDATE, DIRECT, report

    if (
        json.loads(json.dumps(report("detail", folder, seal), allow_nan=False))
        != detail
    ):
        raise ValueError("Detail replay failed")
    from rtm_repair_memodaydory_formula_prepare import TEST
    from rtm_repair_memodaydory_mistake_prepare import targets

    raw = io.load(folder / "formula.json", seal)
    hits = ((raw["scores"] > 0) == targets(TEST)[0]).sum((2, 3), dtype=np.int64)
    if (
        hits.shape != (28, 8)
        or hits.sum(1).tolist() != check["hits"]
        or CANDIDATE != 21
        or tuple(DIRECT) != (1, 2, 5, 6, 7, 12, 13, 14, 15, 18, 19, 20, 25, 26, 27)
    ):
        raise ArithmeticError("Registered paths or totals differ")
    data = _slices(
        hits, raw["ns"], raw["peak"], raw["peak"] - raw["baseline"], CANDIDATE, DIRECT
    )
    return {
        "registration": REG,
        "seal": seal,
        "gridSeal": grid_seal,
        "verified": True,
        "candidate": CANDIDATE,
        "hitsByBatch": hits.tolist(),
        "scales": ["1", "21/20"],
        "singleColumns": [
            "arm",
            "candidateGap",
            "otherGap",
            "candidateGap105",
            "otherGap105",
        ],
        "deficitColumns": ["candidateGap", "envelopeGap"],
        "slices": data,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("capture", "grid", "physical"):
        p = sub.add_parser(name)
        p.add_argument("folder", type=Path)
        if name != "capture":
            p.add_argument("seal")
        if name == "physical":
            p.add_argument("grid_seal")
    args = parser.parse_args()
    if args.cmd == "capture":
        capture(args.folder)
    else:
        data = (
            grid(args.folder, args.seal)
            if args.cmd == "grid"
            else physical(args.folder, args.seal, args.grid_seal)
        )
        print(json.dumps(data, sort_keys=True, allow_nan=False))
