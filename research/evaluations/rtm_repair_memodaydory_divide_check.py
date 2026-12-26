"""Independent NumPy audit of the 27-path Dory question-type trial."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaydory_repeat_check as repeat
from rtm_repair_memodaydory_equal_check import _array
from rtm_repair_memodaydory_gaptrace import validate, validate_scalar
from rtm_repair_memodaydory_route_check import _counts, _matches
from rtm_repair_memodaydory_toggle_check import _finite

DIRECT = (*repeat.DIRECT, 22, 23, 24, 25, 26)
CANDIDATE = 18
TRACED = (7, 8, 9, 10, 18, 19, 20, 21)


def _same(actual, expected, name):
    if not np.array_equal(actual.view(np.uint32), expected.view(np.uint32)):
        raise ValueError(f"Incorrect {name}")


def _prefix(raw, yes, conflict, english, expected_order):
    """Validate the full schedule first, then retain the earlier paths in order."""
    order = _array(raw.get("order"), (8, 27), np.int64, "order")
    if (
        not np.array_equal(order, expected_order)
        or (np.sort(order) != np.arange(27)).any()
    ):
        raise ValueError("Invalid comparison schedule")
    previous = {k: raw.get(k) for k in ("numeric", "shared", "signal")}
    previous["order"] = order[order < 18].reshape(8, 18)
    previous["scores"] = _finite(raw, "scores", (27, 8, 4, 2))[:18]
    for name in ("early", "h42", "vectors", "diag"):
        width = 6 if name == "diag" else 3072
        previous[name] = _finite(raw, name, (len(TRACED), 8, 8, width))[:4]
    for name in ("ns", "peak", "baseline"):
        values = _array(raw.get(name), (27, 8), np.int64, name)
        if (values <= 0).any():
            raise ValueError(f"Nonpositive {name}")
        previous[name] = values[:18]
    if (raw["baseline"] > raw["peak"]).any():
        raise ValueError("Peak below baseline RSS")
    repeat._validate(previous, yes, conflict, english, previous["order"])


def _switches(raw):
    s, numeric, signal = raw["scores"], raw["numeric"], raw["signal"]
    for arm, numeric_path, other in ((18, 8, 9), (24, 2, 17), (25, 2, 11), (26, 2, 12)):
        expected = np.where(numeric[..., None], s[numeric_path], s[other])
        _same(s[arm], expected, f"switched scores on path {arm}")
    inactive = ~signal.repeat(2, axis=1)
    for name in ("early", "h42", "vectors", "diag"):
        trace = raw[name]
        expected = np.where(numeric.repeat(2, axis=1)[..., None], trace[1], trace[2])
        _same(trace[4], expected, f"{name} on path 18")
        for idx in (5, 6, 7):
            _same(
                trace[idx][inactive],
                trace[1][inactive],
                f"inactive {name} on path {TRACED[idx]}",
            )
    for arm in (19, 20, 21):
        _same(s[arm][~signal], s[8][~signal], f"inactive scores on path {arm}")


def _gaps(raw, frozen):
    xend = _finite(raw, "xend", (8, 8, 3072))
    report = _finite(raw, "report", xend.shape)
    planned = _finite(raw, "planned", (3, *xend.shape))
    post = _finite(raw, "post", planned.shape)
    gap = _finite(raw, "gap", (5, 8, 4))
    cap = _finite(raw, "cap", gap.shape)
    margins = _finite(raw, "margins", (2, 8, 8))
    adjustment = _finite(raw, "adjustment", margins.shape)
    params = {}
    sigma = _finite(frozen, "sigma", (1,))
    for idx, width, rank in ((12, 3073, 4), (10, 3073, 1), (7, 6145, 1)):
        params[idx] = (
            _finite(frozen, f"w{idx}", (width, rank)),
            _finite(frozen, f"v{idx}", (rank, 3072 if rank == 4 else 1)),
            sigma,
        )
    # The same endpoints and clipping scale are used before either transform.
    _same(planned[1], -planned[0], "reverse plan")
    for i in range(1, 5):
        _same(gap[i], gap[0], "shared gap")
        _same(cap[i], cap[0] if i < 3 else cap[0] * sigma, "shared cap")
    scores = raw["scores"].reshape(27, 8, 8)
    for m in margins:
        _same(m, scores[2], "plain direct margins")
    for b, enable in enumerate(raw["signal"]):
        for j, mode in enumerate(("soft", "soft", "half")):
            validate(
                xend[b],
                gap[j, b],
                cap[j, b],
                planned[j, b],
                post[j, b],
                raw["early"][5 + j, b],
                params[12],
                enable,
                mode,
                j == 1,
            )
        for j, idx in enumerate((10, 7)):
            validate_scalar(
                scores[22 + j, b],
                margins[j, b],
                adjustment[j, b],
                xend[b],
                report[b],
                gap[3 + j, b],
                cap[3 + j, b],
                params[idx],
                enable,
            )


def _resources(raw, hits):
    times = [sorted(row) for row in raw["ns"].tolist()]
    totals = list(map(sum, times))
    peaks = list(map(max, raw["peak"].tolist()))
    extra = list(map(max, (raw["peak"] - raw["baseline"]).tolist()))
    best = min(DIRECT, key=lambda k: (-hits[k], totals[k], k))
    c = CANDIDATE
    cost = False
    if hits[c] and hits[best]:
        ratio = Fraction(totals[c], hits[c]) / Fraction(totals[best], hits[best])
        cost = max(ratio, Fraction(peaks[c], peaks[best])) <= Fraction(21, 20)
    return {
        "seconds": [t / 10**9 for t in totals],
        "perCorrect": [
            t / (n * 10**9) if n else None for t, n in zip(totals, hits, strict=True)
        ],
        "medianSeconds": [(t[3] + t[4]) / (2 * 10**9) for t in times],
        "p95Seconds": [(7 * t[6] + 13 * t[7]) / (20 * 10**9) for t in times],
        "minSeconds": [t[0] / 10**9 for t in times],
        "maxSeconds": [t[-1] / 10**9 for t in times],
        "peakMiB": [p / 2**20 for p in peaks],
        "extraMiB": [p / 2**20 for p in extra],
        "bestDirect": best,
        "cost": cost,
    }


def check(raw, yes, conflict, english, expected_order, saved, frozen):
    """Audit the saved scorecard and measured writes without running Dory."""
    _prefix(raw, yes, conflict, english, expected_order)
    _switches(raw)
    _gaps(raw, frozen)
    counts = _counts(raw["scores"], yes, conflict, english)
    hits, by = counts["hits"], counts["byType"]
    resources = _resources(raw, hits)
    c = CANDIDATE
    gates = {
        "improved": hits[c] >= hits[9] + 2
        and all(x >= y for x, y in zip(by[c], by[9], strict=True)),
        "moreCorrect": hits[c] > max(hits[0], hits[resources["bestDirect"]]),
        "betterThanPrior": hits[c] > max(hits[j] for j in (6, 7, 8, 9, 19, 20, 21)),
        "source": hits[c] > hits[10],
    }
    audited = {
        **counts,
        **resources,
        **gates,
        "superior": resources["cost"] and all(gates.values()),
    }
    for key, expected in audited.items():
        if key not in saved or not _matches(saved[key], expected):
            raise ValueError(f"Incorrect divide field {key}")
    return {**{k: saved[k] for k in audited}, "reproduced": True}
