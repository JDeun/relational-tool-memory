"""R8858. Score bilingual report interpretation and separately timed answers."""

import numpy as np
import rtm_repair_memodaynotice_data as data
from rtm_repair_memodaynotice_policy import METHODS
from rtm_repair_memodayonestate_score import _codes

TIMED = (0, 1, 2, 3, 6, 7)
SEED = 885305


def _cost(raw, reference, target):
    """Only the first report pair per policy was measured, including direct."""
    timed = _codes(raw["timedPred"], (6, 64), 2)
    for key in (
        "wallMs",
        "cpuMs",
        "peakExtra",
        "cacheBytes",
        "storageBytes",
        "baseBytes",
        "tokens",
        "forwards",
    ):
        x = raw[key]
        if x.shape != (6, 64) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f"Invalid measurement {key}")
    if (raw["wallMs"] <= 0).any():
        raise ValueError("Missing completion time")
    counters = raw["mJ"]
    if counters.shape != (6, 8, 2) or counters.dtype.kind not in "iu":
        raise ValueError("Expected eight energy intervals per method")
    start, end = np.moveaxis(counters, -1, 0)
    valid = ((start >= 0) & (end > start)).all(-1)
    mj = np.full(6, -1, dtype=np.int64)
    mj[valid] = (end[valid] - start[valid]).sum(-1)
    energy = np.where(valid, mj / 1000, -1.0)
    hits = (timed == target[None, :, 0]).sum(1)
    latency = np.quantile(raw["wallMs"], [0.5, 0.95], axis=1, method="linear").T
    wall = raw["wallMs"].sum(1, dtype=np.float64)
    peak = raw["peakExtra"].max(1)
    drift = (timed != reference).sum(1)
    qualifies = (
        valid[0]
        & valid[2]
        & (hits[0] > 0)
        & (hits[2] > 0)
        & (mj[2] * hits[0] <= mj[0] * hits[2])
        & (latency[2] <= latency[0]).all()
        & (peak[2] <= peak[0])
        & (drift == 0).all()
    )
    return {
        "timedHits": hits,
        "drift": drift,
        "wallMs": wall,
        "cpuMs": raw["cpuMs"].sum(1, dtype=np.float64),
        "wallQuantile": latency,
        "peak": peak,
        "cachePeak": raw["cacheBytes"].max(1),
        "storagePeak": raw["storageBytes"].max(1),
        "basePeak": raw["baseBytes"].max(1),
        "tokens": raw["tokens"].sum(1),
        "forwards": raw["forwards"].sum(1),
        "energyJ": energy,
        "joulesPerCorrect": np.divide(
            energy, hits, out=np.full(6, -1.0), where=valid & (hits > 0)
        ),
        "goodput": 1000 * hits / wall,
        "throughput": 64000 / wall,
        "costPass": qualifies,
    }


def _paired(correct):
    """Keep both languages and all four report combinations together."""
    grouped = correct.reshape(2, 32, 2, 8, 4).sum((2, 4))
    diff = grouped[:, :, 2, None] - grouped[:, :, [0, 1, 3]]
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    sampled = diff[:, draws].sum(2) / 256
    return diff.sum(1) / 256, np.quantile(sampled, [0.025, 0.975], axis=1).transpose(
        1, 2, 0
    )


def _split(correct, mask):
    return np.stack([(correct & m).sum((1, 3)) for m in (mask, ~mask)], axis=-1)


def summarize(raw, choice, lock, truth):
    choice = _codes(choice, (64,), 2)
    source = _codes(truth["source"], (64,), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    target = _codes(truth["target"], (64, 4), 2)
    p = np.arange(64)
    np.testing.assert_array_equal(target, reports[p, :, source])
    combinations = 2 * reports[..., 0] + reports[..., 1]
    if len(raw) != 2 or not np.all(np.sort(combinations, axis=-1) == np.arange(4)):
        raise ValueError(
            "Expected both backbones and four distinct report pairs per policy"
        )
    pred = _codes(lock["pred"], (2, 64, 8, 2, 4), 2)
    math = _codes(lock["arithmetic"], (2, 64, 7))
    rebuild = _codes(lock["rebuild"], (2, 64, 2, 4), 2)
    selected = np.where(choice[None, :, None, None], pred[:, :, :, 1], pred[:, :, :, 0])
    correct = selected == target[None, :, None]
    follows = selected == reports[p, :, choice][None, :, None]
    both = pred == reports.transpose(0, 2, 1)[None, :, None]
    same = (reports[..., 0] == reports[..., 1])[None, :, None]
    english = (p % 2 == 0)[None, :, None, None]
    hits = correct.sum((1, 3))
    agreement = _split(correct, same)
    delta, ci = _paired(correct)

    labels = np.stack([_codes(row["arithmetic"], (64,)) for row in raw])
    np.testing.assert_array_equal(labels[0], labels[1])
    math_hits = np.stack(
        [(math[:, p, arm] == labels).sum(1) for arm in (0, 1 + choice, 3 + choice)],
        axis=1,
    )
    opposite = np.where(choice[None, :, None], pred[:, :, 2, 0], pred[:, :, 2, 1])
    damaged = (rebuild[:, :, 0] == opposite).sum((1, 2))
    restored = (rebuild[:, :, 1] == selected[:, :, 2]).sum((1, 2))
    passed = (
        (hits[:, 2, None] >= hits[:, [0, 1, 3]] + 6).all(1)
        & (ci[..., 0] > 0).all(1)
        & (damaged == 256)
        & (restored == 256)
        & (math_hits[:, 1] + 1 >= math_hits[:, 0])
    )
    boost = (agreement[:, 6:8] - agreement[:, 4:6] >= np.array([7, -3])).all(-1)
    reference = selected[:, :, TIMED, 0].transpose(0, 2, 1)
    costs = [_cost(r, reference[i], target) for i, r in enumerate(raw)]
    measured = {k: np.stack([c[k] for c in costs]) for k in costs[0]}
    measured["costPass"] &= passed
    return {
        "target": target,
        "correctSources": np.asarray((choice == source).sum()),
        "hits": hits,
        "fidelity": follows.sum((1, 3)),
        "instructed": both.sum((1, 4)),
        "joint": both.all(3).sum((1, 3)),
        "byAgreement": agreement,
        "fidelityByAgreement": _split(follows, same),
        "byLanguage": _split(correct, english),
        "fidelityByLanguage": _split(follows, english),
        "arithmeticHits": math_hits,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "boostPass": boost,
        **measured,
    }


def report():
    ep, qwen, gemma, lock = map(data.read, range(8854, 8858))
    result = summarize((qwen, gemma), ep["choice"], lock, data.labels())
    return {
        "run": 8858,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8853, 8858)],
        "methods": METHODS,
        "timed": [METHODS[k] for k in TIMED],
        "seed": SEED,
        "layout": (
            "Model by method. Hits use true source, fidelity uses selected report. "
            "Subgroups are same/different or English/Korean. Joint requires both instructed reports. "
            "Arithmetic uses off, selected internal and selected explicit. "
            "Paired actual-rate differences are internal minus direct, off and explicit. "
            "Boost tests internal then explicit against their respective simple contrasts. "
            "Timing covers one question per policy. Wall and CPU totals and policy p50/p95 in ms, "
            "peak bytes, questions/s and correct/s. Missing energy or undefined J/correct is -1."
        ),
    }, result


if __name__ == "__main__":
    data.io.save(data.file(8858, "score"), *report())
