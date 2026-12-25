"""Independent audit of the 33-path Dory digit-prefix trial."""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaydory_divide_check as divide
from rtm_repair_memodaydory_divide_check import _same
from rtm_repair_memodaydory_equal_check import _array
from rtm_repair_memodaydory_route_check import _counts, _matches
from rtm_repair_memodaydory_toggle_check import _finite

DIRECT = (*divide.DIRECT, 29, 30, 31)
CANDIDATE = 27
TRACED = (*divide.TRACED, 27, 28, 32)


def _prefix(raw, yes, conflict, english, expected_order, frozen):
    order = _array(raw.get("order"), (8, 33), np.int64, "order")
    if (
        not np.array_equal(order, expected_order)
        or (np.sort(order) != np.arange(33)).any()
    ):
        raise ValueError("Invalid comparison schedule")
    prior = dict(raw)
    prior["order"] = order[order < 27].reshape(8, 27)
    prior["scores"] = _finite(raw, "scores", (33, 8, 4, 2))[:27]
    for key in ("early", "h42", "vectors", "diag"):
        d = 6 if key == "diag" else 3072
        prior[key] = _finite(raw, key, (len(TRACED), 8, 8, d))[: len(divide.TRACED)]
    for key in ("ns", "peak", "baseline"):
        values = _array(raw.get(key), (33, 8), np.int64, key)
        if (values <= 0).any():
            raise ValueError(f"Nonpositive {key}")
        prior[key] = values[:27]
    if (raw["baseline"] > raw["peak"]).any():
        raise ValueError("Peak below baseline RSS")
    divide._prefix(prior, yes, conflict, english, prior["order"])
    divide._switches(prior)
    divide._gaps(prior, frozen)


def _paths(raw, conflict):
    near = _array(raw.get("near"), (8, 4), np.bool_, "near")
    boundary = _array(raw.get("boundary"), (8, 4), np.bool_, "boundary")
    distinct = raw["signal"] & raw["numeric"]
    if (
        near.sum() != 4
        or boundary.sum() != 4
        or (near & (~distinct | conflict)).any()
        or (boundary & (~distinct | ~conflict)).any()
    ):
        raise ValueError("Invalid near or boundary mask")
    s = raw["scores"]
    contracted = raw["shared"] | near
    for k, source in ((29, 2), (30, 24), (31, 26), (32, 8)):
        mean = s[source].mean(axis=-1, keepdims=True, dtype=np.float32)
        expected = np.where(contracted[..., None], mean, s[source])
        _same(s[k], expected, f"averaged scores on path {k}")

    base = TRACED.index(8)
    if raw["early"][base].any():
        raise ValueError("Unexpected early write on path 8")
    for arm, reference, changed in (
        (27, 8, near),
        (28, 27, boundary),
        (32, 8, np.zeros_like(near)),
    ):
        idx, source = TRACED.index(arm), TRACED.index(reference)
        if arm != 32:
            _same(
                s[arm][~changed],
                s[reference][~changed],
                f"unchanged scores on path {arm}",
            )
        for key in ("early", "h42"):
            _same(raw[key][idx], raw[key][base], f"{key} on path {arm}")
        _same(
            raw["diag"][idx, ..., 0], raw["diag"][base, ..., 0], f"probe on path {arm}"
        )
        keep = ~changed.repeat(2, axis=1)
        for key in ("diag", "vectors"):
            _same(
                raw[key][idx][keep],
                raw[key][source][keep],
                f"unchanged {key} on path {arm}",
            )

    # The pre-write states and probes are shared. Only the signed coefficient
    # changes at the new sites. Reconstruct the clipped pair displacement.
    left, right = (raw["h42"][base, :, j::2].astype(float) for j in (0, 1))
    diff = (left - right) / 2
    length = np.linalg.norm(diff, axis=-1)
    cap = 0.05 * np.minimum(
        np.linalg.norm(left, axis=-1), np.linalg.norm(right, axis=-1)
    )
    clipped = diff * np.minimum(1, cap / np.maximum(length, 1e-30))[..., None]
    probes = raw["diag"][base, ..., 0].astype(float)
    gap = abs(probes[:, ::2] - probes[:, 1::2])
    ordinary = gap / (gap + np.log(3.0))
    for arm, mask in (
        (8, raw["shared"]),
        (27, contracted),
        (28, contracted | boundary),
    ):
        idx = TRACED.index(arm)
        diag, vec = raw["diag"][idx], raw["vectors"][idx]
        gate = np.where(mask, -1, ordinary)
        if (diag[..., 1][mask.repeat(2, axis=1)] != -1).any():
            raise ValueError(f"Missing contraction on path {arm}")
        expected = clipped * gate[..., None]
        if not np.array_equal(vec[:, ::2], -vec[:, 1::2]) or not np.allclose(
            vec[:, ::2], expected, rtol=1e-5, atol=1e-6
        ):
            raise ValueError(f"Invalid paired vectors on path {arm}")
        written = np.linalg.norm(expected, axis=-1)
        fraction = written / np.maximum(cap, 1e-30)
        fields = np.stack((gate, cap, length, written, fraction), axis=-1)
        if not np.allclose(
            diag[..., 1:], fields.repeat(2, axis=1), rtol=1e-5, atol=1e-6
        ):
            raise ValueError(f"Invalid layer-42 diagnostics on path {arm}")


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
    """Verify the original trial, added interventions and saved primary fields."""
    _prefix(raw, yes, conflict, english, expected_order, frozen)
    _paths(raw, conflict)
    counts = _counts(raw["scores"], yes, conflict, english)
    hits, by = counts["hits"], counts["byType"]
    resources = _resources(raw, hits)
    c = CANDIDATE
    gates = {
        "improved": hits[c] >= hits[8] + 1
        and all(x >= y for x, y in zip(by[c], by[8], strict=True)),
        "moreCorrect": hits[c] > max(hits[0], hits[resources["bestDirect"]]),
        "betterThanPrior": hits[c]
        > max(hits[j] for j in (6, 7, 8, 9, 10, 18, 19, 20, 21)),
        "source": hits[c] > max(hits[28], hits[32]),
    }
    audited = {
        **counts,
        **resources,
        **gates,
        "superior": resources["cost"] and all(gates.values()),
    }
    for key, expected in audited.items():
        if key not in saved or not _matches(saved[key], expected):
            raise ValueError(f"Incorrect digit field {key}")
    return {**{k: saved[k] for k in audited}, "reproduced": True}
