"""R8879. Replay transferred thresholds, source changes and timed reuse."""

from fractions import Fraction
from math import fsum

import numpy as np
import rtm_repair_memodaybulletin_data as data
import rtm_repair_memodaycentered_data as centered
from rtm_repair_memodaybulletin_first import ROWS as FIRST
from rtm_repair_memodaybulletin_second import ROWS as SECOND
from rtm_repair_memodaynotice_verify import _margin
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _latency, _percentile
from rtm_repair_memodaytransfer_check import _orders

eq = np.testing.assert_array_equal
POLICIES = np.arange(64)
ROWS = FIRST + SECOND
SEED = 887301
TIMED = [0, 0, 2, 3, 1]


def evidence(obs, ep, truth):
    """Derive the historical and diagnostic outcomes without the live service."""
    _check(ep["median"], (2, 2, 2, 8), "median")
    eq(
        ep["median"],
        centered.read(8870)["median"],
        strict=True,
        err_msg="frozen threshold",
    )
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
    rank = np.random.default_rng(SEED + 1)
    priority = changed | (receipts[:, 0] != receipts[:, 1])
    calls = np.zeros(64, dtype=bool)
    for i in range(0, 64, 8):
        chosen = sorted(i + rank.permutation(8), key=lambda j: -priority[j])[:3]
        calls[chosen] = True
    eq(obs["calls"], calls)
    ids = np.flatnonzero(calls)
    bit = receipts[:, 0].copy()
    bit[ids] = source[ids]
    bit[np.random.default_rng(SEED + 2).permutation(ids)[:6]] ^= 1
    eq(obs["probe"][~calls], -1)
    eq(obs["probe"][calls, :2], probe[calls])
    eq(obs["probe"][calls, 2], probe[ids, bit[ids]])
    eq(ep["choice"], bit, strict=True, err_msg="choice")

    layout = np.random.default_rng(SEED + 3)
    answers = np.empty((64, 4, 2), dtype=np.int64)
    for i in POLICIES:
        q, ya, na, yb, nb = ROWS[i // 2][i % 2]
        eq(obs["questions"][i], q)
        for j, pattern in enumerate(layout.permutation(4)):
            a, b = divmod(pattern, 2)
            answers[i, j] = [a, b]
            eq(obs["reports"][i, j], [(na, ya)[a], (nb, yb)[b]])
        eq(obs["display"][i], layout.permutation([0, 0, 1, 1]))
    eq(truth["truth"], answers)
    eq(truth["target"], answers[POLICIES, :, source])
    scheduler = np.random.default_rng(SEED + 5)
    eq(ep["order"], np.stack([scheduler.permutation(5) for _ in range(8)]))


def decode(raw, thresholds):
    """The arithmetic continuation uses the old family ordering with language remapped."""
    for name, shape in (
        ("scores", (64, 7, 4, 2, 2)),
        ("directScores", (64, 2, 4, 2, 2)),
        ("mathScores", (64, 7, 8)),
        ("timedScores", (5, 64, 4, 2, 2)),
    ):
        _check(raw[name], shape, name)
    family = 2 * (POLICIES // 16) + POLICIES % 2
    offset = (POLICIES // 2) % 8
    eq(raw["arithmetic"], (5 * offset + family) % 8)
    m = _margin(raw["scores"])
    margins = np.empty((64, 8, 2, 4))
    margins[:, 0] = _margin(raw["directScores"])
    margins[:, 1] = m[:, :1]
    for bit in (0, 1):
        for k, first in ((2, 1), (3, 3)):
            selected, opposite = m[:, first + bit], m[:, first + 1 - bit]
            margins[:, k, bit] = selected
            margins[:, k + 2, bit] = selected - opposite
            margins[:, k + 4, bit] = 2 * selected - opposite
    _check(margins, (64, 8, 2, 4), "margins")
    cut = thresholds[POLICIES // 32, POLICIES % 2]
    timed = _margin(raw["timedScores"]) > cut[:, TIMED].T[:, :, None]
    eq(raw["timedPred"], timed, err_msg="timedPred")
    return {
        "margins": margins,
        "pred": (margins > cut[:, :, None, None]).astype(np.int64),
        "zero": (margins > 0).astype(np.int64),
        "rebuild": (m[:, 5:7] > cut[:, 2, None, None]).astype(np.int64),
        "arithmetic": raw["mathScores"].argmax(-1),
    }


def check_work(obs, ep, raw):
    """Replay first uses and cache hits from actual selected report strings."""
    eq(raw["order"], ep["order"])
    for name in (
        "tokens",
        "forwards",
        "cacheBytes",
        "storageBytes",
        "baseBytes",
        "peakExtra",
        "reserved",
        "wallMs",
        "cpuMs",
    ):
        values = raw[name]
        eq(values.shape, (5, 64, 4), err_msg=name)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid {name}")
    if (raw["wallMs"] <= 0).any():
        raise ValueError("Missing request latency")
    first = np.zeros((64, 4), dtype=np.int64)
    for i, bit in enumerate(ep["choice"]):
        reports = obs["reports"][i, :, bit].tolist()
        for j, text in enumerate(reports):
            start = reports.index(text)
            first[i, j] = int(start == j)
            eq(
                raw["timedScores"][1, i, j],
                raw["timedScores"][1, i, start],
                err_msg="memo logits",
            )
        for source in (0, 1):
            texts = obs["reports"][i, :, source].tolist()
            logits = raw["directScores"][i, source]
            for j, text in enumerate(texts):
                eq(
                    logits[j],
                    logits[texts.index(text)],
                    err_msg="diagnostic repeated report",
                )
    eq(first.sum(1), 2)
    forwards = np.ones((5, 64, 4), dtype=np.int64)
    forwards[1] = first
    forwards[2:, :, 0] += 1
    eq(raw["forwards"], forwards, err_msg="forwards")
    tokens = raw["tokens"]
    eq(tokens[1], first * tokens[0], err_msg="memo tokens")
    eq(tokens[2:], np.broadcast_to(tokens[2], (3, 64, 4)), err_msg="prefix tokens")
    eq(tokens > 0, forwards > 0)
    eq(raw["storageBytes"][:2], 0)
    cache = raw["cacheBytes"]
    eq(cache[:2], 0)
    if (cache[2] <= 0).any():
        raise ValueError("Missing prefix")
    eq(cache[2:], np.broadcast_to(cache[2, :, :1], (3, 64, 4)), err_msg="cacheBytes")


def resources(raw, selected, target, unique, safety):
    wall = raw["wallMs"]
    ms = np.array([fsum(arm.ravel()) for arm in wall])
    qs = np.array(
        [[_latency(x.ravel()) for x in (arm[:, :1], arm[:, 1:], arm)] for arm in wall]
    )
    pred = raw["timedPred"]
    drift = (pred != selected[TIMED]).sum((1, 2))
    memo = (pred[1] != pred[0]).sum()
    hits = (pred == target).sum((1, 2))
    peak = raw["peakExtra"].max((1, 2))
    counters = raw["mJ"]
    eq(counters.shape, (5, 8, 2))
    if counters.dtype.kind not in "iu":
        raise ValueError("Noninteger device counter")
    energy = np.full(5, -1.0)
    per_hit = np.full(5, -1.0)
    exact = [None] * 5
    for k, groups in enumerate(counters.tolist()):
        if all(0 <= a < b for a, b in groups):
            mj = sum(b - a for a, b in groups)
            energy[k] = mj / 1000
            if hits[k]:
                exact[k] = Fraction(mj, int(hits[k]))
                per_hit[k] = float(exact[k] / 1000)

    def beats(i):
        return (
            hits[2] * ms[i] > hits[i] * ms[2]
            and qs[2, 2, 1] <= qs[i, 2, 1]
            and peak[2] <= peak[i]
            and exact[2] is not None
            and exact[i] is not None
            and exact[2] <= exact[i]
        )

    return {
        "timedHits": hits,
        "drift": drift,
        "memoDrift": memo,
        "wallMs": ms,
        "cpuMs": np.array([fsum(arm.ravel()) for arm in raw["cpuMs"]]),
        "wallQuantile": qs,
        "peak": peak,
        "cachePeak": raw["cacheBytes"].max((1, 2)),
        "storagePeak": raw["storageBytes"].max((1, 2)),
        "basePeak": raw["baseBytes"].max((1, 2)),
        "reservedPeak": raw["reserved"].max((1, 2)),
        "tokens": raw["tokens"].sum((1, 2)),
        "forwards": raw["forwards"].sum((1, 2)),
        "energyJ": energy,
        "joulesPerCorrect": per_hit,
        "goodput": hits * 1000 / ms,
        "throughput": 256000 / ms,
        "costPass": unique and safety and not drift.any() and beats(0) and beats(1),
        "memoPass": memo == 0 and 20 * ms[1] <= 13 * ms[0],
    }


def _paired(right):
    family = right.reshape(2, 8, 32, 8).sum(-1)
    reference = np.stack([family[0, 2], *family[1, [0, 1, 3]]])
    difference = family[1, 2] - reference
    draws = np.random.default_rng(887305).integers(32, size=(4096, 32))
    counts = np.stack([np.bincount(indices, minlength=32) for indices in draws])
    sampled = np.sort(difference @ counts.T, axis=1) / 256
    ci = [[_percentile(row, q) for q in (0.025, 0.975)] for row in sampled]
    return difference.sum(1) / 256, np.array(ci)


def audit(obs, ep, raw, lock, truth, model):
    decoded = decode(raw, ep["median"][model])
    for key, values in decoded.items():
        eq(lock[key], values, strict=True, err_msg=key)
    check_work(obs, ep, raw)
    bit = ep["choice"]
    predictions = np.stack([decoded[k] for k in ("zero", "pred")]).transpose(
        0, 2, 1, 3, 4
    )
    selected = np.take_along_axis(predictions, bit[None, None, :, None, None], 3)[
        :, :, :, 0
    ]
    reports = truth["truth"]
    right = selected == truth["target"]
    faithful = selected == reports[POLICIES, :, bit]
    both = predictions == reports.transpose(0, 2, 1)[None, None]
    same = reports[..., 0] == reports[..., 1]
    delta, ci = _paired(right)
    actual = right.sum((2, 3))
    arithmetic = np.array(
        [
            (decoded["arithmetic"][POLICIES, j] == raw["arithmetic"]).sum()
            for j in (0, 1 + bit, 3 + bit)
        ]
    )
    damaged = (decoded["rebuild"][:, 0] == decoded["pred"][POLICIES, 2, 1 - bit]).sum()
    restored = (decoded["rebuild"][:, 1] == selected[1, 2]).sum()
    safety = damaged == restored == 256 and arithmetic[1] + 1 >= arithmetic[0]
    passed = (
        actual[1, 2] >= actual[0, 2] + 8
        and actual[1, 2] * 100 >= 55 * 256
        and ci[0, 0] > 0
    )
    unique = all(
        actual[1, 2] >= actual[1, k] + 6 and ci[j, 0] > 0
        for j, k in enumerate((0, 1, 3), start=1)
    )
    return {
        "hits": actual,
        "fidelity": faithful.sum((2, 3)),
        "yes": selected.sum((2, 3)),
        "changed": (predictions[:, :, :, 0] != predictions[:, :, :, 1]).sum((2, 3)),
        "constant": np.isin(selected.sum(-1), [0, 4]).sum(2),
        "joint": both.all(3).sum((2, 3)),
        "instructed": both.sum((2, 4)),
        "byAgreement": np.stack(
            [right[:, :, mask].sum(2) for mask in (same, ~same)], -1
        ),
        "byLanguage": right.reshape(2, 8, 32, 2, 4).sum((2, 4)),
        "arithmeticHits": arithmetic,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "unique": unique,
        "safety": safety,
        **resources(raw, selected[1], truth["target"], unique, safety),
    }


def report():
    obs, ep, lock, score = map(data.read, (8873, 8874, 8877, 8878))
    truth = data.labels()
    evidence(obs, ep, truth)
    eq(score["target"], truth["target"])
    eq(score["correctSources"], (truth["source"] == ep["choice"]).sum())
    rows = []
    for i in range(2):
        archived = {
            k: lock[k][i] for k in ("margins", "zero", "pred", "rebuild", "arithmetic")
        }
        rows.append(audit(obs, ep, data.read(8875 + i), archived, truth, i))
    checks = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    for key, value in checks.items():
        eq(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, atol=1e-12, rtol=1e-12, err_msg=key
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "run": 8879,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8870, *range(8873, 8879))],
        "layout": "Independent bilingual threshold transfer, policy-scoped text reuse, arithmetic, resource and paired effect checks.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{
            k: checks[k] for k in ("passed", "unique", "safety", "costPass", "memoPass")
        },
    }


if __name__ == "__main__":
    data.io.save(data.file(8879, "verify"), *report())
