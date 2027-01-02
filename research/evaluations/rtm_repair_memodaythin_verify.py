"""R8919. Independently replay measured decisions and trust/cost criteria."""

from fractions import Fraction
from math import fsum

import numpy as np
import rtm_repair_memodaythin_data as data
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _percentile

eq = np.testing.assert_array_equal
SHAPE = (7, 64, 4)
SOFT = 3


def evidence(obs, ep, truth):
    """Recover each selected source and confidence group from observable evidence."""
    for key, limit in (("choice", 2), ("group", 3)):
        _check(ep[key], (64,), key, codes=limit)
    _check(truth["source"], (64,), "source", codes=2)
    _check(truth["truth"], (64, 4, 2), "reports", codes=2)
    _check(truth["target"], (64, 4), "target", codes=2)
    eq(obs["calls"].reshape(8, 8).sum(1), 3)
    eq(np.sort(truth["truth"] @ [2, 1], axis=1), np.tile(np.arange(4), (64, 1)))
    eq(truth["target"], truth["truth"][np.arange(64), :, truth["source"]])

    def source(row):
        a, b, answer = row
        if a == b or answer not in (a, b):
            raise ValueError("Ambiguous or unrecognized source")
        return int(answer == b)

    for i in range(64):
        first, second = map(source, obs["histories"][i])
        if obs["calls"][i]:
            choice = source(obs["probe"][i])
            group = 0
        else:
            eq(obs["probe"][i], -1)
            choice = first
            group = 1 if first != second or obs["changed"][i] else 2
        eq(ep["choice"][i], choice)
        eq(ep["group"][i], group)


def _decode(raw, lock):
    """Only positive scores give a yes. A tie is a no, including on restoration."""
    outputs = {}
    for key, field, shape in (
        ("pred", "timedScore", SHAPE),
        ("intervention", "interventionScore", (4, 64, 4)),
    ):
        scores = raw[field]
        _check(scores, shape, field)
        outputs[key] = (scores > 0).astype(np.int64)
        eq(lock[key], outputs[key], strict=True, err_msg=key)
    if raw["timedPred"].dtype.kind not in "biu" or raw["timedPred"].shape != SHAPE:
        raise ValueError("Invalid timed decision type or shape")
    eq(raw["timedPred"], outputs["pred"], err_msg="timedPred")
    return outputs["pred"], outputs["intervention"]


def _paired(right):
    """Aggregate by policy identifier, then resample via family multiplicities."""
    net = np.zeros((16, 7), dtype=np.int64)
    for i in range(64):
        counts = right[:, i].sum(1)
        net[(i % 32) // 2] += counts[SOFT] - counts
    ids = np.random.default_rng(891307).integers(16, size=(4096, 16))
    frequency = np.stack([np.bincount(row, minlength=16) for row in ids])
    rates = np.sort((frequency @ net).T, axis=1) / 256
    interval = np.array(
        [[_percentile(row, q) for q in (0.025, 0.975)] for row in rates]
    )
    return net.sum(0) / 256, interval


def _cost(raw, hits):
    """Independently pool device counters and compare exact energy fractions."""
    wall = raw["wallMs"]
    peak = raw["peakExtra"]
    counters = raw["mJ"]
    for x, shape, allowed in (
        (wall, SHAPE, "iuf"),
        (peak, SHAPE, "iu"),
        (counters, (7, 8, 2), "iu"),
    ):
        if x.shape != shape or x.dtype.kind not in allowed or not np.isfinite(x).all():
            raise ValueError("Unexpected resource measurements")
    if (wall <= 0).any() or (peak < 0).any():
        raise ValueError("Invalid latency or peak allocation")
    ms = np.array([fsum(path.ravel()) for path in wall])
    p95 = np.array([_percentile(sorted(path.ravel().tolist()), 0.95) for path in wall])
    maximum = np.array([max(path.ravel()) for path in peak])
    joules = np.full(7, -1.0)
    energy = [None] * 7
    for k, intervals in enumerate(counters.tolist()):
        if hits[k] and all(0 <= a < b for a, b in intervals):
            total = sum(b - a for a, b in intervals)
            energy[k] = Fraction(total, int(hits[k]))
            joules[k] = float(energy[k] / 1000)

    def matches(k):
        return (
            energy[SOFT] is not None
            and energy[k] is not None
            and energy[SOFT] <= energy[k]
            and hits[SOFT] * ms[k] >= hits[k] * ms[SOFT]
            and p95[SOFT] <= p95[k]
            and maximum[SOFT] <= maximum[k]
        )

    efficient = (
        energy[SOFT] is not None
        and energy[0] is not None
        and hits[SOFT] >= hits[0]
        and 10 * hits[SOFT] * ms[0] >= 11 * hits[0] * ms[SOFT]
        and p95[SOFT] < p95[0]
        and energy[SOFT] < energy[0]
    )
    return (
        {
            "wallMs": ms,
            "p95": p95,
            "peak": maximum,
            "goodput": 1000 * hits / ms,
            "joulesPerCorrect": joules,
            "efficient": efficient,
        },
        matches(1) and matches(2),
        matches(6),
    )


def audit(raw, lock, group, target):
    """Recount one model's diagnostic changes, paired outcomes and measured costs."""
    pred, intervention = _decode(raw, lock)
    right = pred == target
    hits = np.count_nonzero(right, axis=(1, 2))
    by_group = np.zeros((7, 3), dtype=np.int64)
    for i, g in enumerate(group):
        by_group[:, g] += right[:, i].sum(1)
    changed = np.array([np.count_nonzero(test != pred[SOFT]) for test in intervention])
    _check(raw["arithmetic"], (64,), "arithmetic", codes=8)
    _check(raw["mathScores"], (64, 2, 8), "mathScores")
    math = np.array(
        [
            [max(range(8), key=row.__getitem__) for row in pair]
            for pair in raw["mathScores"]
        ]
    )
    math_changed = np.count_nonzero(math[:, 0] != math[:, 1])
    delta, ci = _paired(right)
    cost, matched, external = _cost(raw, hits)

    def wins(k):
        return hits[SOFT] - hits[k] >= 6 and ci[k, 0] > 0

    safety = changed[2] <= 2 and changed[3] == 0 and math_changed == 0
    passed = safety and wins(4) and wins(5)
    middle = wins(1) and wins(2)
    strong = passed and middle and matched
    return {
        "hits": hits,
        "byGroup": by_group,
        "changed": changed,
        "arithmeticHits": (math == raw["arithmetic"][:, None]).sum(0),
        "arithmeticChanged": np.int64(math_changed),
        "externalChanged": np.int64(np.count_nonzero(pred[6] != pred[SOFT])),
        "delta": delta,
        "ci": ci,
        "safety": safety,
        "passed": passed,
        "middle": middle,
        "strong": strong,
        "unique": strong and wins(6) and external,
        **cost,
    }


def verify(obs, ep, raw, lock, truth, score):
    evidence(obs, ep, truth)
    eq(raw[0]["arithmetic"], raw[1]["arithmetic"])
    rows = []
    for i in range(2):
        frozen = {k: lock[k][i] for k in ("pred", "intervention")}
        rows.append(audit(raw[i], frozen, ep["group"], truth["target"]))
    checked = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    checked["sourceHits"] = np.asarray(
        np.count_nonzero(ep["choice"] == truth["source"])
    )
    if checked.keys() != score.keys():
        raise ValueError("Unverified or missing score field")
    for key, value in checked.items():
        eq(score[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            eq(score[key], value, strict=True, err_msg=key)
    return checked


def report():
    obs, ep, qwen, gemma, lock, score = map(data.read, range(8913, 8919))
    checked = verify(obs, ep, (qwen, gemma), lock, data.labels(), score)
    flags = ("safety", "passed", "middle", "efficient", "strong", "unique")
    return {
        "run": 8919,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8913, 8919)],
        "layout": (
            "Reconstructed source choices, signed timed and intervention decisions, "
            "arithmetic agreement, paired family effects and resource gates. "
            "Reader training and hidden states are outside this replay."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: checked[k] for k in flags},
    }


if __name__ == "__main__":
    data.io.save(data.file(8919, "verify"), *report())
