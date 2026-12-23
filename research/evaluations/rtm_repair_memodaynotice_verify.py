"""R8859. Reconstruct source evidence, binary decisions and paired outcomes."""

from fractions import Fraction
from math import fsum

import numpy as np
import rtm_repair_memodaynotice_data as data
from rtm_repair_memodaynotice_first import ROWS as FIRST
from rtm_repair_memodaynotice_second import ROWS as SECOND
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _latency, _percentile
from rtm_repair_memodaytransfer_check import _orders

eq = np.testing.assert_array_equal
SEED = 885301
ROWS = FIRST + SECOND


def evidence(obs, ep, truth):
    """Replay the history generator and validate the text answer key independently."""
    rng = np.random.default_rng(SEED)
    old, changed = (np.stack([rng.permutation(8) for _ in range(16)]) // 4).reshape(
        2, 64
    )
    source = old.copy()
    source[changed == 1] ^= rng.integers(2, size=32)
    eq(truth["source"], source)
    eq(obs["changed"], changed)
    past = _orders(rng, 2)
    receipt = old[:, None] ^ (rng.random((64, 2)) < 0.20)
    eq(obs["histories"][..., :2], past)
    eq(
        obs["histories"][..., 2],
        np.take_along_axis(past, receipt[..., None], -1)[..., 0],
    )
    _orders(rng, 4)  # The locker service draws unused future offers before its probe.
    diagnostic = _orders(rng, 1)[:, 0]
    tie = np.random.default_rng(SEED + 1)
    eligible = (changed == 1) | (receipt[:, 0] != receipt[:, 1])
    calls = np.zeros(64, dtype=bool)
    for start in range(0, 64, 8):
        order = start + tie.permutation(8)
        calls[sorted(order, key=lambda i: not eligible[i])[:3]] = True
    eq(obs["calls"], calls)
    chosen = np.flatnonzero(calls)
    choice = receipt[:, 0].copy()
    choice[chosen] = source[chosen]
    choice[np.random.default_rng(SEED + 2).permutation(chosen)[:6]] ^= 1
    eq(ep["choice"], choice)
    eq(obs["probe"][~calls], -1)
    eq(obs["probe"][calls, :2], diagnostic[calls])
    eq(obs["probe"][calls, 2], diagnostic[chosen, choice[chosen]])

    layout = np.random.default_rng(SEED + 3)
    order_rng = np.random.default_rng(SEED + 5)
    eq(ep["order"], np.stack([order_rng.permutation(6) for _ in range(8)]))
    bits = np.empty((64, 4, 2), dtype=np.int64)
    for i in range(64):
        question, a_yes, a_no, b_yes, b_no = ROWS[i // 2][i % 2]
        eq(obs["questions"][i], question)
        patterns = layout.permutation(4)
        eq(obs["display"][i], layout.permutation([0, 0, 1, 1]))
        for j, code in enumerate(patterns):
            a, b = divmod(int(code), 2)
            bits[i, j] = [a, b]
            eq(obs["reports"][i, j], [(a_no, a_yes)[a], (b_no, b_yes)[b]])
    eq(truth["truth"], bits)
    eq(truth["target"], bits[np.arange(64), :, source])


def _margin(logits):
    # Subtracting the two digit preferences cancels a constant digit bias.
    first, second = np.moveaxis(logits.astype(np.float64), -1, 0)
    gap = first - second
    return gap[..., 0] - gap[..., 1]


def decode(raw, order):
    """Decode every instruction and separately check the first timed request."""
    for key, shape in (
        ("scores", (64, 7, 4, 2, 2)),
        ("directScores", (64, 2, 4, 2, 2)),
        ("mathScores", (64, 7, 8)),
        ("timedScores", (6, 64, 2, 2, 2)),
    ):
        _check(raw[key], shape, key)
    eq(raw["order"], order)
    p = np.arange(64)
    eq(raw["arithmetic"], (5 * (p % 8) + p // 8) % 8)
    m = _margin(raw["scores"])
    margins = np.empty((64, 8, 2, 4))
    margins[:, 0] = _margin(raw["directScores"])
    for bit in (0, 1):
        margins[:, 1, bit] = m[:, 0]
        for arm, base in ((2, 1), (3, 3)):
            primary, alternate = m[:, base + bit], m[:, base + 1 - bit]
            margins[:, arm, bit] = primary
            margins[:, arm + 2, bit] = primary - alternate
            margins[:, arm + 4, bit] = primary * 2 - alternate
    timed = raw["timedScores"]
    eq(timed[:4, :, 1], 0)
    actual = _margin(timed[:, :, 0])
    actual[4:] = 2 * actual[4:] - _margin(timed[4:, :, 1])
    if not all(np.isfinite(x).all() for x in (m, margins, actual)):
        raise ValueError("Nonfinite report decision")
    eq(raw["timedPred"], (actual > 0).astype(np.int64), err_msg="timedPred")
    return {
        "margins": margins,
        "pred": (margins > 0).astype(np.int64),
        "rebuild": (m[:, 5:7] > 0).astype(np.int64),
        "arithmetic": raw["mathScores"].argmax(-1),
    }


def resources(raw, target, diagnostic):
    for key in (
        "wallMs",
        "cpuMs",
        "peakExtra",
        "tokens",
        "cacheBytes",
        "storageBytes",
        "baseBytes",
        "forwards",
    ):
        x = raw[key]
        eq(x.shape, (6, 64), err_msg=key)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f"Invalid {key}")
    if (raw["wallMs"] <= 0).any():
        raise ValueError("Nonpositive latency")
    eq(raw["forwards"][0], 1)
    eq(raw["forwards"][1:], 2)
    eq(raw["cacheBytes"][0], 0)
    eq(raw["storageBytes"][0], 0)
    if (raw["tokens"][0] <= 0).any():
        raise ValueError("Missing direct prompt")
    for field in ("tokens", "cacheBytes"):
        column = raw[field][1]
        if (column <= 0).any():
            raise ValueError(f"Missing {field}")
        eq(raw[field][1:], np.outer([1, 1, 1, 2, 2], column), err_msg=field)
    eq(raw["mJ"].shape, (6, 8, 2))
    if raw["mJ"].dtype.kind not in "iu":
        raise ValueError("Expected integer energy counters")
    hits = (raw["timedPred"] == target[:, 0]).sum(1)
    ms = np.array([fsum(row) for row in raw["wallMs"]])
    joules = np.full(6, -1.0)
    per_hit = np.full(6, -1.0)
    for i, groups in enumerate(raw["mJ"]):
        if np.isfinite(groups).all() and all(0 <= a < b for a, b in groups):
            joules[i] = sum(b - a for a, b in groups.tolist()) / 1000
            if hits[i]:
                per_hit[i] = joules[i] / hits[i]
    return {
        "timedHits": hits,
        "drift": (raw["timedPred"] != diagnostic[[0, 1, 2, 3, 6, 7], :, 0]).sum(1),
        "wallMs": ms,
        "wallQuantile": np.array([_latency(row) for row in raw["wallMs"]]),
        "cpuMs": np.array([fsum(row) for row in raw["cpuMs"]]),
        "peak": raw["peakExtra"].max(1),
        "cachePeak": raw["cacheBytes"].max(1),
        "storagePeak": raw["storageBytes"].max(1),
        "basePeak": raw["baseBytes"].max(1),
        "tokens": raw["tokens"].sum(1),
        "forwards": raw["forwards"].sum(1),
        "energyJ": joules,
        "joulesPerCorrect": per_hit,
        "goodput": 1000 * hits / ms,
        "throughput": 64000 / ms,
    }


def _paired(correct):
    """Draw bilingual question families together, preserving all four reports."""
    rng = np.random.default_rng(885305)
    draws = rng.integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(x, minlength=32) for x in draws])
    counts = correct.reshape(8, 32, 8).sum(-1)
    net = counts[2] - counts[[0, 1, 3]]
    boot = np.sort(net @ weights.T, axis=1) / 256
    ci = [[_percentile(row, q) for q in (0.025, 0.975)] for row in boot]
    return net.sum(1) / 256, np.asarray(ci)


def audit(raw, ep, truth, lock):
    decoded = decode(raw, ep["order"])
    for k, values in decoded.items():
        eq(lock[k], values, strict=True, err_msg=k)
    pred = decoded["pred"]
    p, bit = np.arange(64), ep["choice"]
    chosen = pred[p, :, bit, :].transpose(1, 0, 2)
    reports = truth["truth"]
    # Within one policy the direct prompt is identical when the other source
    # changes. The diagnostic forwards for those duplicates are shared.
    for source in range(2):
        for positive in (0, 1):
            keep = reports[:, :, source] == positive
            paired = raw["directScores"][:, source][keep].reshape(64, 2, 2, 2)
            eq(paired[:, 0], paired[:, 1], err_msg="direct duplicate")
    follows = pred == reports.transpose(0, 2, 1)[:, None]
    actual = chosen == truth["target"]
    faithful = chosen == reports[p, :, bit]
    same = reports[..., 0] == reports[..., 1]

    def split(mask):
        return np.column_stack([mask[:, same].sum(1), mask[:, ~same].sum(1)])

    def languages(mask):
        return mask.reshape(8, 32, 2, 4).sum((1, 3))

    damaged = (decoded["rebuild"][:, 0] == pred[p, 2, 1 - bit]).sum()
    restored = (decoded["rebuild"][:, 1] == pred[p, 2, bit]).sum()
    arithmetic = np.array(
        [
            (decoded["arithmetic"][p, j] == raw["arithmetic"]).sum()
            for j in (0, 1 + bit, 3 + bit)
        ]
    )
    cost = resources(raw, truth["target"], chosen)
    delta, ci = _paired(actual)
    improvement = split(actual)[6:8] - split(actual)[4:6]
    passed = (
        (delta * 256 >= 6).all()
        and (ci[:, 0] > 0).all()
        and damaged == restored == 256
        and arithmetic[1] >= arithmetic[0] - 1
    )
    latency = cost["wallQuantile"]

    def energy_per_correct(i):
        mj = sum(b - a for a, b in raw["mJ"][i].tolist())
        return Fraction(mj, int(cost["timedHits"][i]))

    return {
        "hits": actual.sum((1, 2)),
        "fidelity": faithful.sum((1, 2)),
        "instructed": follows.sum((0, 3)),
        "joint": follows.all(2).sum((0, 2)),
        "byAgreement": split(actual),
        "fidelityByAgreement": split(faithful),
        "byLanguage": languages(actual),
        "fidelityByLanguage": languages(faithful),
        "arithmeticHits": arithmetic,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "boostPass": (improvement[:, 0] >= 7) & (improvement[:, 1] >= -3),
        "costPass": passed
        and (cost["joulesPerCorrect"][[0, 2]] > 0).all()
        and energy_per_correct(2) <= energy_per_correct(0)
        and (latency[2] <= latency[0]).all()
        and cost["peak"][2] <= cost["peak"][0]
        and not cost["drift"].any(),
        **cost,
    }


def report():
    obs, ep, lock, score = map(data.read, (8853, 8854, 8857, 8858))
    truth = data.labels()
    evidence(obs, ep, truth)
    eq(score["target"], truth["target"])
    eq(score["correctSources"], (ep["choice"] == truth["source"]).sum())
    rows = []
    for i in range(2):
        frozen = {k: lock[k][i] for k in ("margins", "pred", "rebuild", "arithmetic")}
        rows.append(audit(data.read(8855 + i), ep, truth, frozen))
    verified = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    for k, v in verified.items():
        eq(score[k].shape, v.shape, err_msg=k)
        if v.dtype.kind == "f":
            np.testing.assert_allclose(score[k], v, rtol=1e-12, atol=1e-12, err_msg=k)
        else:
            eq(score[k], v, err_msg=k)
    return {
        "run": 8859,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8853, 8859)],
        "layout": "Independent replay of source checks, text polarity, paired confidence intervals and timed resource gates.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: verified[k] for k in ("passed", "boostPass", "costPass")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8859, "verify"), *report())
