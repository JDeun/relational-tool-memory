"""R8832. Replay noisy checks, cache allocations, timed responses and gates."""

from itertools import combinations
from math import fsum

import numpy as np
import rtm_repair_memodayplatform_data as data
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _latency

eq = np.testing.assert_array_equal


def evidence(obs, ep, truth):
    """Independently apply the query budget, noise ranks and allocation ties."""
    past = obs["histories"]
    receipts = past[..., 2] == past[..., 1]
    changed = obs["changed"].astype(bool)
    priority = (receipts[:, 0] != receipts[:, 1]) | changed
    check_rng = np.random.default_rng(882602)
    tie_rng = np.random.default_rng(882604)
    calls = np.zeros(64, dtype=bool)
    ties = []
    for i in range(8):
        order = 8 * i + check_rng.permutation(8)
        calls[sorted(order, key=lambda p: not priority[p])[:3]] = True
        ties.append(8 * i + tie_rng.permutation(8))
    eq(calls, obs["calls"])
    wrong_order = np.random.default_rng(882603).permutation(np.flatnonzero(calls))
    probe = obs["probe"]
    eq(probe.shape, (3, 64, 3))
    eq(probe[:, ~calls], -1)
    eq(probe[1:, :, :2], np.stack([probe[0, :, :2]] * 2))
    if np.any(probe[0, calls, 0] == probe[0, calls, 1]):
        raise ValueError("Indistinguishable probe")
    choice = np.tile(receipts[:, 0].astype(np.int64), (3, 1))
    paired = np.zeros((3, 3, 64), dtype=bool)
    for regime, count in enumerate((0, 6, 18)):
        result = truth["source"].copy()
        result[wrong_order[:count]] ^= 1
        idx = np.flatnonzero(calls)
        eq(probe[regime, idx, 2], probe[regime, idx, result[idx]])
        choice[regime, calls] = result[calls]
        votes = (receipts == choice[regime, :, None]).sum(-1) * 2 - 2
        support = np.where(changed, 0, votes) + calls
        if "weight" in ep:
            eq(ep["weight"][regime], support)
        paired[regime, 0] = calls
        for order in ties:
            paired[regime, 1, order[:3]] = True
            paired[regime, 2, sorted(order, key=lambda p: -support[p])[:3]] = True
    eq(ep["choice"], choice)
    eq(ep["paired"], paired)
    rng = np.random.default_rng(882605)
    eq(ep["order"], np.stack([rng.permutation(8) for _ in range(8)]))
    eq(truth["target"], obs["future"][np.arange(64), :, truth["source"]])


def _pick(z, lo, hi):
    return np.where(z[..., hi] > z[..., lo], hi, lo)


def decode(raw, future, ep):
    """Derive all three counterfactual panels and the separate physical run."""
    _check(future, (64, 4, 2), "future", codes=8)
    _check(raw["scores"], (64, 9, 4, 8), "scores")
    _check(raw["mathScores"], (64, 9, 8), "mathScores")
    _check(raw["timedScores"], (8, 64, 4, 2, 8), "timedScores")
    eq(raw["order"], ep["order"])
    if "directRepeats" in raw:
        eq(raw["directRepeats"], 512)
    p = np.arange(64)
    eq(raw["arithmetic"], (5 * (p % 8) + p // 8) % 8)
    scores = raw["scores"].astype(np.float64)
    timed = raw["timedScores"].astype(np.float64)
    eq(timed[0], 0)
    pred = np.empty((3, 8, 64, 4), dtype=np.int64)
    native = np.empty((64, 9, 4), dtype=np.int64)
    contrast = np.empty((64, 2, 4), dtype=np.int64)
    rebuild = np.empty_like(contrast)
    actual = np.empty((8, 64, 4), dtype=np.int64)
    widths = np.zeros((8, 64), dtype=np.int64)
    for i in range(64):
        c, u, v = ep["paired"][1, :, i].astype(int)
        widths[:, i] = [0, 1 + c, 1 + u, 1 + v, 1 + v, 1 + v, 1, 2]
        for j, offers in enumerate(future[i]):
            lo, hi = sorted(offers)
            if lo == hi:
                raise ValueError("Identical offers")
            z = scores[i, :, j]
            native[i, :, j] = _pick(z, lo, hi)
            for bit in (0, 1):
                contrast[i, bit, j] = _pick(z[1 + bit] - z[2 - bit], lo, hi)
            rebuild[i, :, j] = _pick(z[[5, 7]] - z[[6, 8]], lo, hi)
            for r, bit in enumerate(ep["choice"][:, i]):
                single = native[i, 1 + bit, j]
                double = contrast[i, bit, j]
                checked, uniform, consensus = ep["paired"][r, :, i]
                explicit = z[3 + bit] - z[4 - bit] if consensus else z[3 + bit]
                pred[r, :, i, j] = (
                    offers[bit],
                    double if checked else single,
                    double if uniform else single,
                    double if consensus else single,
                    _pick(explicit, lo, hi),
                    lo if consensus else native[i, 0, j],
                    single,
                    double,
                )
            actual[0, i, j] = offers[ep["choice"][1, i]]
            for arm in range(1, 8):
                head, alt = timed[arm, i, j]
                row = head - alt if widths[arm, i] == 2 else head
                actual[arm, i, j] = _pick(row, lo, hi)
    eq(timed[widths == 1][:, :, 1, :], 0)
    eq(actual, raw["timedPred"], strict=True, err_msg="timedPred")
    for k in ("tokens", "cacheBytes"):
        eq(raw[k], widths * raw[k][6], err_msg=k)
        if (raw[k][6] <= 0).any():
            raise ValueError("Missing single-cache work")
    return {
        "pred": pred,
        "native": native,
        "contrast": contrast,
        "rebuild": rebuild,
        "arithmetic": raw["mathScores"].argmax(-1),
    }


def resources(raw, target, diagnostic):
    for name in ("wallMs", "cpuMs", "peakExtra", "forwards"):
        values = raw[name]
        eq(values.shape, (8, 64))
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid {name}")
    if (raw["wallMs"] <= 0).any():
        raise ValueError("Nonpositive response time")
    eq(raw["peakExtra"][0], 0)
    eq(raw["forwards"][0], 0)
    eq(raw["forwards"][1:], 2)
    eq(raw["mJ"].shape, (8, 8, 2))
    eq(raw["mJ"][0], -1)
    hits = np.count_nonzero(raw["timedPred"] == target, axis=(1, 2))
    ms = np.asarray([fsum(row) for row in raw["wallMs"]])
    stats = np.asarray([_latency(row) for row in raw["wallMs"]])
    peak = raw["peakExtra"].max(1)
    energy = [-1] * 8
    joules = np.full(8, -1.0)
    per_hit = np.full(8, -1.0)
    for arm in range(1, 8):
        readings = raw["mJ"][arm].tolist()
        if all(0 <= a < b and np.isfinite(b) for a, b in readings):
            energy[arm] = sum(b - a for a, b in readings)
            joules[arm] = energy[arm] / 1000
            if hits[arm]:
                per_hit[arm] = joules[arm] / hits[arm]

    def beats(other):
        return (
            hits[3] >= hits[other] + 6
            and ms[3] <= 1.02 * ms[other]
            and hits[3] * ms[other] > hits[other] * ms[3]
            and per_hit[3] > 0
            and per_hit[other] > 0
            and 100 * energy[3] * int(hits[other]) <= 105 * energy[other] * int(hits[3])
        )

    return {
        "timedHits": hits,
        "drift": np.count_nonzero(raw["timedPred"] != diagnostic, axis=(1, 2)),
        "wallMs": ms,
        "wallQuantile": stats,
        "cpuMs": np.array([fsum(row) for row in raw["cpuMs"]]),
        "peak": peak,
        "tokens": raw["tokens"].sum(-1),
        "cachePeak": raw["cacheBytes"].max(-1),
        "forwards": raw["forwards"].sum(-1),
        "energyJ": joules,
        "joulesPerCorrect": per_hit,
        "goodput": hits * 1000 / ms,
        "passed": beats(1) and beats(2),
        "directWin": hits[3] > hits[0]
        and (stats[3] <= stats[0]).all()
        and peak[3] <= peak[0],
    }


def audit(raw, future, ep, target, frozen):
    decoded = decode(raw, future, ep)
    for k, values in decoded.items():
        eq(frozen[k], values, strict=True, err_msg=k)
    pred, native, contrast = (decoded[k] for k in ("pred", "native", "contrast"))
    correct = pred == target
    hits = correct.sum((2, 3))
    # Average all 56 triples explicitly in each template.
    uniform = np.zeros(3)
    for start in range(0, 64, 8):
        subset = correct[:, 6:8, start : start + 8].sum(-1)
        increment = subset[:, 1] - subset[:, 0]
        uniform += subset[:, 0].sum(1) + np.mean(
            [increment[:, triple].sum(1) for triple in combinations(range(8), 3)],
            axis=0,
        )
    gain = hits[:, 1] - uniform
    readers = [native[:, 1:3], native[:, 3:5], contrast]
    follows = [x == future.transpose(0, 2, 1) for x in readers]
    p, bit = np.arange(64), ep["choice"][1]
    damaged = np.count_nonzero(decoded["rebuild"][:, 0] == contrast[p, 1 - bit])
    restored = np.count_nonzero(decoded["rebuild"][:, 1] == contrast[p, bit])
    math = np.array(
        [
            np.count_nonzero(decoded["arithmetic"][p, a] == raw["arithmetic"])
            for a in (0, 1 + bit)
        ]
    )
    timing = resources(raw, target, pred[1])
    count = timing["timedHits"]
    return {
        "hits": hits,
        "offHits": np.count_nonzero(native[:, 0] == target),
        "instructed": np.array([x.sum((0, 2)) for x in follows]),
        "joint": np.array([x.all(1).sum() for x in follows]),
        "arithmeticHits": math,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "uniformExpected": uniform,
        "checkedGain": gain,
        "decline": (gain[0] - gain[2]) * 100 >= 5 * 256,
        "unique": timing["passed"]
        and count[3] >= max(count[4:6]) + 6
        and damaged == restored == 256
        and math[1] + 1 >= math[0]
        and not timing["drift"].any(),
        **timing,
    }


def report():
    obs, ep, lock, score = map(data.read, (8826, 8827, 8830, 8831))
    truth = data.labels()
    evidence(obs, ep, truth)
    eq(score["target"], truth["target"])
    eq(score["correctSources"], (ep["choice"] == truth["source"]).sum(1))
    rows = []
    for i in range(2):
        frozen = {
            k: lock[k][i]
            for k in ("pred", "native", "contrast", "rebuild", "arithmetic")
        }
        rows.append(
            audit(data.read(8828 + i), obs["future"], ep, truth["target"], frozen)
        )
    verified = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    for k, v in verified.items():
        if v.dtype.kind == "f":
            np.testing.assert_allclose(score[k], v, rtol=1e-12, atol=1e-12, err_msg=k)
        else:
            eq(score[k], v, err_msg=k)
    return {
        "run": 8832,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8826, 8832)],
        "layout": "Independent replay of noisy assignments, ordered cache contrasts, timed work, gains and gates.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: verified[k] for k in ("passed", "unique", "directWin", "decline")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8832, "verify"), *report())
