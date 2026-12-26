"""R8819. Independent replay of room decisions, timed work and adoption gates."""

from math import fsum

import numpy as np
import rtm_repair_memodaypush_data as data
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _latency

eq = np.testing.assert_array_equal


def evidence(public, ep, truth):
    """Reconstruct the priority order and the source implied by each receipt."""
    rows = public["histories"]
    receipts = rows[..., 2] == rows[..., 1]
    priority = (public["changed"] == 1) | (receipts[:, 0] != receipts[:, 1])
    rng = np.random.default_rng(881302)
    called = np.zeros(64, dtype=bool)
    for i in range(8):
        order = rng.permutation(8) + 8 * i
        called[sorted(order, key=lambda p: not priority[p])[:3]] = True
        eq(ep["order"][i], np.random.default_rng(881303 + i).permutation(4))
    eq(public["calls"], called)
    probe = public["probe"]
    eq(probe[~called], -1)
    eq(probe[called, 2] == probe[called, 1], truth["source"][called])
    choice = np.where(called, probe[:, 1] == probe[:, 2], receipts[:, 0]).astype(
        np.int64
    )
    eq(choice, public["choice"])
    eq(choice, ep["choice"])
    eq(truth["target"], public["future"][np.arange(64), :, truth["source"]])
    return choice


def decode(raw, future, choice):
    """Use only the offered numbers. The lower number wins an exact tie."""
    _check(future, (64, 4, 2), "future", codes=8)
    _check(choice, (64,), "choice", codes=2)
    _check(raw["scores"], (64, 9, 4, 8), "scores")
    _check(raw["mathScores"], (64, 9, 8), "mathScores")
    _check(raw["timedScores"], (4, 64, 4, 2, 8), "timedScores")
    scores = raw["scores"].astype(np.float64)
    timed = raw["timedScores"].astype(np.float64)
    eq(timed[0], 0)
    eq(timed[1:3, ..., 1, :], 0)
    pred = np.empty((64, 9, 4), dtype=np.int64)
    contrast = np.empty((64, 2, 4), dtype=np.int64)
    actual = np.empty((4, 64, 4), dtype=np.int64)
    for p, bit in enumerate(choice):
        for j, offers in enumerate(future[p]):
            lo, hi = sorted(offers)
            if lo == hi:
                raise ValueError("Identical room numbers")
            s = scores[p, :, j]
            pred[p, :, j] = np.where(s[:, hi] > s[:, lo], hi, lo)
            margin = s[1] - s[2]
            contrast[p, 0, j] = hi if margin[hi] > margin[lo] else lo
            contrast[p, 1, j] = hi if margin[hi] < margin[lo] else lo
            actual[0, p, j] = offers[bit]
            for arm in (1, 2, 3):
                z = timed[arm, p, j]
                read = z[0] if arm < 3 else z[bit] - z[1 - bit]
                actual[arm, p, j] = hi if read[hi] > read[lo] else lo
    eq(raw["timedPred"], actual, strict=True, err_msg="timedPred")
    p = np.arange(64)
    eq(raw["arithmetic"], (5 * (p % 8) + p // 8) % 8)
    return {
        "pred": pred,
        "contrast": contrast,
        "arithmetic": raw["mathScores"].argmax(-1),
    }


def resources(raw, target, reference):
    """Aggregate timed decisions separately from joint diagnostic choices."""
    for k in ("wallMs", "cpuMs", "peakExtra", "tokens", "cacheBytes", "forwards", "mJ"):
        x = raw[k]
        eq(x.shape, (4, 8, 2) if k == "mJ" else (4, 64), err_msg=k)
        if not np.isfinite(x).all() or np.any(x < (-1 if k == "mJ" else 0)):
            raise ValueError(f"Invalid measurement {k}")
    if np.any(raw["wallMs"] <= 0):
        raise ValueError("Nonpositive service time")
    for k in ("peakExtra", "tokens", "cacheBytes", "forwards"):
        eq(raw[k][0], 0, err_msg=k)
    eq(raw["forwards"][1:], 2)
    eq(raw["mJ"][0], -1)
    hits = np.count_nonzero(raw["timedPred"] == target, axis=(1, 2))
    energy = np.full(4, -1.0)
    per_hit = np.full(4, -1.0)
    for arm in (1, 2, 3):
        groups = raw["mJ"][arm].tolist()
        if all(0 <= start < stop for start, stop in groups):
            energy[arm] = fsum(stop - start for start, stop in groups) / 1000
            if hits[arm]:
                per_hit[arm] = energy[arm] / hits[arm]
    ms = np.array([fsum(row) for row in raw["wallMs"]])
    latency = np.array([_latency(row) for row in raw["wallMs"]])
    peak = raw["peakExtra"].max(-1)
    half = all(
        np.array_equal(raw[k][2] * 2, raw[k][3]) for k in ("tokens", "cacheBytes")
    )
    return {
        "timedHits": hits,
        "drift": np.count_nonzero(raw["timedPred"] != reference, axis=(1, 2)),
        "wallMs": ms,
        "cpuMs": np.array([fsum(row) for row in raw["cpuMs"]]),
        "wallQuantile": latency,
        "peak": peak,
        "cachePeak": raw["cacheBytes"].max(-1),
        "tokens": raw["tokens"].sum(-1),
        "forwards": raw["forwards"].sum(-1),
        "energyJ": energy,
        "joulesPerCorrect": per_hit,
        "goodput": hits * 1000 / ms,
        "costPass": half and latency[2, 0] < latency[3, 0] and peak[2] < peak[3],
        "directWin": hits[2] > hits[0]
        and np.all(latency[2] <= latency[0])
        and peak[2] <= peak[0],
    }


def audit(raw, future, choice, target, lock):
    decisions = decode(raw, future, choice)
    for k, v in decisions.items():
        eq(lock[k], v, strict=True, err_msg=k)
    pred = decisions["pred"]
    groups = np.zeros((5, 4), dtype=np.int64)
    group_hits = np.zeros((6, 4), dtype=np.int64)
    instructed = np.zeros((5, 2), dtype=np.int64)
    math = np.zeros(4, dtype=np.int64)
    reference = np.empty((4, 64, 4), dtype=np.int64)
    damaged = restored = 0
    for p, bit in enumerate(choice):
        readers = [
            pred[p, [0, 0]],
            pred[p, 1:3],
            pred[p, 3:5],
            pred[p, 5:7],
            decisions["contrast"][p],
        ]
        for k, pair in enumerate(readers):
            follows = pair == future[p].T
            instructed[k] += follows.sum(-1)
            groups[k, p // 16] += np.count_nonzero(follows[0] & follows[1])
            group_hits[k, p // 16] += np.count_nonzero(pair[bit] == target[p])
        reference[0, p] = future[p, :, bit]
        reference[1:, p] = [readers[k][bit] for k in (1, 3, 4)]
        group_hits[5, p // 16] += np.count_nonzero(reference[0, p] == target[p])
        damaged += np.count_nonzero(pred[p, 7] == readers[3][1 - bit])
        restored += np.count_nonzero(pred[p, 8] == readers[3][bit])
        arms = [0, 1 + bit, 3 + bit, 5 + bit]
        math += decisions["arithmetic"][p, arms] == raw["arithmetic"][p]
    joint, hits = groups.sum(-1), group_hits.sum(-1)
    improved = (
        joint[3] >= joint[1] + 13 and hits[3] >= hits[1] and damaged == restored == 256
    )
    passed = (
        improved
        and min(instructed[3]) >= 231
        and joint[3] >= 205
        and joint[3] + 5 >= joint[2]
        and math[3] + 1 >= math[0]
    )
    return {
        "hits": hits,
        "instructed": instructed,
        "joint": joint,
        "byGroup": groups,
        "hitsByGroup": group_hits,
        "arithmeticHits": math,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "improved": improved,
        "passed": passed,
        **resources(raw, target, reference),
    }


def report():
    public, ep, lock, score = map(data.read, (8813, 8814, 8817, 8818))
    truth = data.labels()
    choice = evidence(public, ep, truth)
    eq(lock["source"], choice)
    eq(score["correctSources"], np.asarray((choice == truth["source"]).sum()))
    eq(score["target"], truth["target"])
    checked = []
    for i in range(2):
        raw = data.read(8815 + i)
        if "order" in raw:
            eq(raw["order"], ep["order"])
        local = {k: lock[k][i] for k in ("pred", "arithmetic", "contrast")}
        checked.append(audit(raw, public["future"], choice, truth["target"], local))
    results = {k: np.stack([row[k] for row in checked]) for k in checked[0]}
    for key, value in results.items():
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "run": 8819,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8813, 8819)],
        "layout": "Independent replay of assignments, native and timed decisions, grouped counts, resource traces and gates.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: results[k] for k in ("improved", "passed", "costPass", "directWin")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8819, "verify"), *report())
