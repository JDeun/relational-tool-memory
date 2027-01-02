"""R8900. Verify source selection from stored values, answers and timed work."""

from fractions import Fraction
from math import fsum

import numpy as np
import rtm_repair_memodaycentered_data as centered
import rtm_repair_memodayvalve_data as data
from rtm_repair_memodaynotice_verify import _margin
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _latency, _percentile
from rtm_repair_memodaytransfer_check import _orders
from rtm_repair_memodayvalve_first import ROWS as FIRST
from rtm_repair_memodayvalve_second import ROWS as SECOND

eq = np.testing.assert_array_equal
P = np.arange(64)
ROWS = FIRST + SECOND
SEED = 889401
TIMED = [0, 2, 5, 6, 4]
CUTS = [0, 1, 2, 3, 1, 2, 3, 1, 2, 3]


def evidence(obs, ep, truth):
    """Reconstruct the new text layout and history-only source choices."""
    _check(ep["median"], (2, 2, 2, 8), "median")
    eq(ep["median"], centered.read(8870)["median"], strict=True)
    rng = np.random.default_rng(SEED)
    old, changed = np.stack([rng.permutation(8) // 4 for _ in range(16)]).reshape(2, 64)
    source = old.copy()
    source[changed == 1] ^= rng.integers(2, size=32)
    eq(truth["source"], source)
    eq(obs["changed"], changed)
    past = _orders(rng, 2)
    receipts = old[:, None] ^ (rng.random((64, 2)) < 0.2)
    eq(obs["histories"][..., :2], past)
    eq(
        obs["histories"][..., 2],
        np.take_along_axis(past, receipts[..., None], 2)[..., 0],
    )
    _orders(rng, 4)
    probe = _orders(rng, 1)[:, 0]
    priority = changed | (receipts[:, 0] != receipts[:, 1])
    tie = np.random.default_rng(SEED + 1)
    calls = np.zeros(64, dtype=bool)
    for i in range(0, 64, 8):
        calls[sorted(i + tie.permutation(8), key=lambda j: -priority[j])[:3]] = True
    eq(obs["calls"], calls)
    chosen = np.flatnonzero(calls)
    bit = receipts[:, 0].copy()
    bit[chosen] = source[chosen]
    bit[np.random.default_rng(SEED + 2).permutation(chosen)[:6]] ^= 1
    eq(obs["probe"][~calls], -1)
    eq(obs["probe"][calls, :2], probe[calls])
    eq(obs["probe"][calls, 2], probe[chosen, bit[chosen]])
    eq(ep["choice"], bit, strict=True, err_msg="choice")

    layout = np.random.default_rng(SEED + 3)
    answers = np.empty((64, 4, 2), dtype=np.int64)
    eq(len(set(obs["reports"].flat)), 512)
    for i in P:
        text = ROWS[i // 2][i % 2]
        eq(obs["questions"][i], text[0])
        answers[i] = [divmod(v, 2) for v in layout.permutation(4)]
        eq(obs["display"][i], layout.permutation([0, 0, 1, 1]))
        for b in range(2):
            for polarity in range(2):
                slots = np.flatnonzero(answers[i, :, b] == polarity)
                variants = text[2 + 2 * b - polarity :: 4]
                eq(
                    obs["reports"][i, slots, b],
                    [variants[j] for j in layout.permutation(2)],
                    err_msg="reports",
                )
    eq(truth["truth"], answers)
    eq(truth["target"], answers[P, :, source])
    scheduler = np.random.default_rng(SEED + 5)
    eq(ep["order"], np.stack([scheduler.permutation(5) for _ in range(8)]))


def verify_cosine(raw):
    """Use double-precision dots and lengths, retaining GPU ties for routing."""
    layer = raw["layer"]
    eq(layer.shape, (64,))
    if layer.dtype.kind not in "iu" or (layer < 1).any() or np.unique(layer).size != 1:
        raise ValueError("Expected a consistent layer at or after the second block")
    slots = raw["slots"]
    if slots.ndim != 4 or slots.shape[-1] == 0 or slots.dtype != np.float32:
        raise ValueError("Expected nonempty float32 slot vectors")
    _check(slots, (64, 7, 3, slots.shape[-1]), "slots")
    _check(raw["cosine"], (64, 7, 2), "cosine")
    v = slots.astype(np.float64)
    norms = np.maximum(np.linalg.norm(v, axis=-1), 1e-12)
    dot = np.einsum("...ik,...k->...i", v[:, :, :2], v[:, :, 2])
    cosine = dot / (norms[:, :, :2] * norms[:, :, 2:])
    np.testing.assert_allclose(
        raw["cosine"], cosine, rtol=0, atol=2e-5, err_msg="cosine"
    )
    return np.max(np.abs(cosine - raw["cosine"]))


def decode(raw, median):
    for key, shape in (
        ("scores", (64, 3, 7, 4, 2, 2)),
        ("directScores", (64, 2, 4, 2, 2)),
        ("mathScores", (64, 7, 8)),
        ("timedScores", (5, 64, 4, 2, 2)),
    ):
        _check(raw[key], shape, key)
    eq(raw["arithmetic"], (5 * ((P // 2) % 8) + 2 * (P // 16) + P % 2) % 8)
    readers = _margin(raw["scores"])
    margins = np.empty((64, 10, 2, 4))
    margins[:, 0] = _margin(raw["directScores"])
    for mode in range(3):
        start = 1 + 3 * mode
        margins[:, start] = readers[:, mode, :1]
        margins[:, start + 1] = readers[:, mode, 1:3]
        margins[:, start + 2] = readers[:, mode, 3:5]
    cut = median[P // 32, P % 2][:, CUTS]
    actual = _margin(raw["timedScores"]) > cut[:, TIMED].T[:, :, None]
    eq(raw["timedPred"], actual, err_msg="timedPred")
    return {
        "margins": margins,
        "pred": (margins > cut[:, :, None, None]).astype(np.int64),
        "rebuild": (readers[:, 1, 5:7] > cut[:, 5, None, None]).astype(np.int64),
        "arithmetic": raw["mathScores"].argmax(-1),
        "route": (raw["cosine"][..., 1] > raw["cosine"][..., 0]).astype(np.int64),
    }


def check_work(raw, ep, route):
    eq(raw["order"], ep["order"])
    shape = (5, 64, 4)
    for key in (
        "wallMs",
        "cpuMs",
        "peakExtra",
        "baseBytes",
        "reserved",
        "cacheBytes",
        "storageBytes",
        "tokens",
        "forwards",
    ):
        x = raw[key]
        eq(x.shape, shape, err_msg=key)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f"Invalid {key}")
    if (
        (raw["wallMs"] <= 0).any()
        or (raw["tokens"] <= 0).any()
        or (raw["cacheBytes"][1:] <= 0).any()
    ):
        raise ValueError("Missing request work")
    expected = np.ones(shape, dtype=np.int64)
    expected[1:, :, 0] = 2
    eq(raw["forwards"], expected, err_msg="forwards")
    eq(raw["cacheBytes"][0], 0)
    eq(raw["storageBytes"][0], 0)
    eq(
        raw["tokens"][1:],
        np.broadcast_to(raw["tokens"][1], (4, 64, 4)),
        err_msg="tokens",
    )
    eq(
        raw["cacheBytes"][1:],
        np.broadcast_to(raw["cacheBytes"][1, :, :1], (4, 64, 4)),
        err_msg="cacheBytes",
    )
    timed = raw["timedCosine"]
    _check(timed, (*shape, 2), "timedCosine")
    eq(timed[:2], 0)
    if np.max(np.abs(timed)) > 1 + 2e-5:
        raise ValueError("Invalid timed cosine")
    np.testing.assert_allclose(
        timed[2:], np.broadcast_to(timed[2:, :, :1], timed[2:].shape), rtol=0, atol=2e-5
    )
    bit = ep["choice"]
    expected_routes = np.stack([route[P, 1 + bit], route[P, 3 + bit], route[:, 0]])
    used = timed[2:, :, :, 1] > timed[2:, :, :, 0]
    return (used != expected_routes[..., None]).sum((1, 2))


def resources(raw, chosen, target, eligible):
    timed = raw["timedPred"]
    hits = (timed == target).sum((1, 2))
    drift = (timed != chosen[TIMED]).sum((1, 2))
    wall = raw["wallMs"]
    ms = np.array([fsum(arm.ravel()) for arm in wall])
    latency = np.array(
        [[_latency(x.ravel()) for x in (arm[:, :1], arm[:, 1:], arm)] for arm in wall]
    )
    peak = raw["peakExtra"].max((1, 2))
    p95 = latency[:, 2, 1]
    energy = np.full(5, -1.0)
    per_hit = np.full(5, -1.0)
    exact = [None] * 5
    eq(raw["mJ"].shape, (5, 8, 2))
    if raw["mJ"].dtype.kind not in "iu":
        raise ValueError("Noninteger energy counters")
    for k, groups in enumerate(raw["mJ"].tolist()):
        if all(0 <= a < b for a, b in groups):
            mj = sum(b - a for a, b in groups)
            energy[k] = mj / 1000
            if hits[k]:
                exact[k] = Fraction(mj, int(hits[k]))
                per_hit[k] = float(exact[k] / 1000)
    goodput = hits * 1000 / ms
    change = [float(x[2]) - float(x[1]) for x in (ms, p95, peak, goodput, per_hit)]
    if exact[1] is None or exact[2] is None:
        change[-1] = -1.0
    return {
        "timedHits": hits,
        "drift": drift,
        "wallMs": ms,
        "wallQuantile": latency,
        "cpuMs": np.array([fsum(arm.ravel()) for arm in raw["cpuMs"]]),
        "peak": peak,
        "cachePeak": raw["cacheBytes"].max((1, 2)),
        "storagePeak": raw["storageBytes"].max((1, 2)),
        "basePeak": raw["baseBytes"].max((1, 2)),
        "reservedPeak": raw["reserved"].max((1, 2)),
        "tokens": raw["tokens"].sum((1, 2)),
        "forwards": raw["forwards"].sum((1, 2)),
        "energyJ": energy,
        "joulesPerCorrect": per_hit,
        "goodput": goodput,
        "throughput": 256000 / ms,
        "filterDelta": np.asarray(change),
        "costPass": eligible
        and not drift.any()
        and hits[2] * ms[0] > hits[0] * ms[2]
        and p95[2] <= p95[0]
        and peak[2] <= peak[0]
        and exact[2] is not None
        and exact[0] is not None
        and exact[2] <= exact[0],
    }


def _paired(correct):
    net = correct.reshape(10, 32, 8).sum(-1)
    diff = net[5] - net[[2, 0, 6, 4]]
    draws = np.random.default_rng(889405).integers(32, size=(4096, 32))
    counts = np.stack([np.bincount(row, minlength=32) for row in draws])
    boot = np.sort(diff @ counts.T, axis=1) / 256
    ci = [[_percentile(row, q) for q in (0.025, 0.975)] for row in boot]
    return diff.sum(1) / 256, np.array(ci)


def audit(raw, ep, lock, truth, model):
    error = verify_cosine(raw)
    decoded = decode(raw, ep["median"][model])
    for key, x in decoded.items():
        eq(lock[key], x, strict=True, err_msg=key)
    route, pred = decoded["route"], decoded["pred"]
    drift = check_work(raw, ep, route)
    route_hits = np.array(
        [(route[:, i] == 0).sum() + (route[:, i + 1] == 1).sum() for i in (1, 3)]
    )
    bit = ep["choice"]
    chosen = pred[P, :, bit].transpose(1, 0, 2)
    right = chosen == truth["target"]
    hits = right.sum((1, 2))
    reports = truth["truth"]
    both = pred == reports.transpose(0, 2, 1)[:, None]
    same = reports[..., 0] == reports[..., 1]
    joint = both.all(2).transpose(1, 0, 2)
    conflict = joint[:, ~same].sum(1)
    damaged = (decoded["rebuild"][:, 0] == pred[P, 5, 1 - bit]).sum()
    restored = (decoded["rebuild"][:, 1] == chosen[5]).sum()
    arithmetic = np.array(
        [
            (decoded["arithmetic"][P, k] == raw["arithmetic"]).sum()
            for k in (0, 1 + bit, 3 + bit)
        ]
    )
    delta, ci = _paired(right)
    safety = damaged == restored == 256 and arithmetic[1] >= arithmetic[0] - 1
    passed = (
        safety
        and route_hits[0] >= 124
        and conflict[5] >= max(conflict[2], conflict[8]) + 12
        and hits[5] >= hits[2] + 8
        and ci[0, 0] > 0
    )
    unique = (delta[1:] * 256 >= 6).all() and (ci[1:, 0] > 0).all()
    return (
        {
            "hits": hits,
            "yes": chosen.sum((1, 2)),
            "fidelity": (chosen == reports[P, :, bit]).sum((1, 2)),
            "changed": (pred[:, :, 0] != pred[:, :, 1]).sum((0, 2)),
            "joint": joint.sum((1, 2)),
            "conflictJoint": conflict,
            "instructed": both.sum((0, 3)),
            "byLanguage": right.reshape(10, 32, 2, 4).sum((1, 3)),
            "byAgreement": np.stack(
                [right[:, mask].sum(1) for mask in (same, ~same)], -1
            ),
            "routeHits": route_hits,
            "arithmeticHits": arithmetic,
            "damagedMatch": damaged,
            "restoredMatch": restored,
            "delta": delta,
            "ci": ci,
            "passed": passed,
            "unique": unique,
            "safety": safety,
            **resources(raw, chosen, truth["target"], unique and safety),
        },
        error,
        drift,
    )


def report():
    obs, ep, lock, score = map(data.read, (8894, 8895, 8898, 8899))
    truth = data.labels()
    evidence(obs, ep, truth)
    eq(score["target"], truth["target"])
    eq(score["correctSources"], (truth["source"] == ep["choice"]).sum())
    rows, errors, drifts = [], [], []
    for model in range(2):
        archived = {
            k: lock[k][model]
            for k in ("margins", "pred", "rebuild", "arithmetic", "route")
        }
        row, error, drift = audit(data.read(8896 + model), ep, archived, truth, model)
        rows.append(row)
        errors.append(error)
        drifts.append(drift)
    checks = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    for key, value in checks.items():
        eq(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "run": 8900,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8870, *range(8894, 8900))],
        "layout": "Independent CPU cosine replay, GPU tie decisions, conflicting requests and timed costs. Timed route drift counts internal, explicit and off requests per model.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "maxCosError": np.array(errors),
        "timedRouteDrift": np.stack(drifts),
        **{k: checks[k] for k in ("passed", "unique", "safety", "costPass")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8900, "verify"), *report())
