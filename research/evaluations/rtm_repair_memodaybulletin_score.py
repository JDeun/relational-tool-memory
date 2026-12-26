"""R8878. Frozen decision thresholds and five sequential serving paths."""

import numpy as np
import rtm_repair_memodaybulletin_data as data
from rtm_repair_memodayonestate_score import _codes

SEED = 887305
TIMED = (0, 0, 2, 3, 1)
SHAPE = (2, 64, 8, 2, 4)


def _paired(correct):
    """Resample whole bilingual families while keeping the old thresholds fixed."""
    groups = correct.reshape(2, 2, 32, 2, 8, 4).sum((3, 5))
    zero, fixed = groups[:, 0], groups[:, 1]
    rivals = np.concatenate((zero[..., 2:3], fixed[..., [0, 1, 3]]), axis=-1)
    diff = fixed[..., 2:3] - rivals
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    samples = diff[:, draws].sum(2) / 256
    ci = np.quantile(samples, (0.025, 0.975), axis=1)
    return diff.sum(1) / 256, np.moveaxis(ci, 0, -1)


def _cost(raw, reference, target):
    """Include the first build and return CPU verdicts even on memo hits."""
    shape = (2, 5, 64, 4)
    timed = _codes(np.stack([r["timedPred"] for r in raw]), shape, 2)
    hits = (timed == target).sum((2, 3))
    drift = (timed != reference).sum((2, 3))
    memo_drift = (timed[:, 1] != timed[:, 0]).sum((1, 2))

    def measurements(key):
        x = np.stack([r[key] for r in raw])
        if (
            x.shape != shape
            or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError(f"Invalid measurement {key}")
        return x

    wall = measurements("wallMs").astype(np.float64, copy=False)
    if (wall <= 0).any():
        raise ValueError("Nonpositive request duration")
    total = wall.sum((2, 3))
    latency = np.stack(
        [
            np.quantile(x, (0.5, 0.95), axis=(2, 3), method="linear")
            for x in (wall[..., :1], wall[..., 1:], wall)
        ],
        axis=-1,
    ).transpose(1, 2, 3, 0)
    peak = measurements("peakExtra").max((2, 3))
    counters = np.stack([r["mJ"] for r in raw])
    if counters.shape != (2, 5, 8, 2) or counters.dtype.kind not in "iu":
        raise ValueError("Expected eight energy intervals per path")
    start, end = np.moveaxis(counters, -1, 0)
    valid = ((start >= 0) & (end > start)).all(-1)
    mj = np.full((2, 5), -1, dtype=np.int64)
    mj[valid] = (end[valid] - start[valid]).sum(-1)
    energy = np.where(valid, mj / 1000, -1.0)
    available = valid & (hits > 0)
    p95 = latency[:, :, 2, 1]
    # Compare to each direct path using exact millijoules per correct answer.
    beats = (
        (hits[:, 2, None] * total[:, :2] > hits[:, :2] * total[:, 2, None])
        & (p95[:, 2, None] <= p95[:, :2])
        & (peak[:, 2, None] <= peak[:, :2])
        & available[:, 2, None]
        & available[:, :2]
        & (mj[:, 2, None] * hits[:, :2] <= mj[:, :2] * hits[:, 2, None])
    )
    return {
        "timedHits": hits,
        "drift": drift,
        "memoDrift": memo_drift,
        "wallMs": total,
        "cpuMs": measurements("cpuMs").sum((2, 3), dtype=np.float64),
        "wallQuantile": latency,
        "peak": peak,
        "cachePeak": measurements("cacheBytes").max((2, 3)),
        "storagePeak": measurements("storageBytes").max((2, 3)),
        "basePeak": measurements("baseBytes").max((2, 3)),
        "reservedPeak": measurements("reserved").max((2, 3)),
        "tokens": measurements("tokens").sum((2, 3)),
        "forwards": measurements("forwards").sum((2, 3)),
        "energyJ": energy,
        "joulesPerCorrect": np.divide(
            energy, hits, out=np.full((2, 5), -1.0), where=available
        ),
        "goodput": hits * 1000 / total,
        "throughput": 256000 / total,
        "costPass": (drift == 0).all(1) & beats.all(1),
        "memoPass": (memo_drift == 0) & (20 * total[:, 1] <= 13 * total[:, 0]),
    }


def summarize(raw, choice, lock, truth):
    choice = _codes(choice, (64,), 2)
    source = _codes(truth["source"], (64,), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    target = _codes(truth["target"], (64, 4), 2)
    p = np.arange(64)
    np.testing.assert_array_equal(target, reports[p, :, source])
    combinations = 2 * reports[..., 0] + reports[..., 1]
    if not (np.sort(combinations, axis=1) == np.arange(4)).all():
        raise ValueError("Expected four distinct report pairs per policy")
    pred = np.stack([_codes(lock[k], SHAPE, 2) for k in ("zero", "pred")], axis=1)
    chosen = np.where(
        choice[None, None, :, None, None], pred[..., 1, :], pred[..., 0, :]
    )
    correct = chosen == target[None, None, :, None]
    follows = chosen == reports[p, :, choice][None, None, :, None]
    both = pred == reports.transpose(0, 2, 1)[None, None, :, None]
    same = (reports[..., 0] == reports[..., 1])[None, None, :, None]
    english = (p % 2 == 0)[None, None, :, None, None]

    def split(mask):
        return np.stack([(correct & m).sum((2, 4)) for m in (mask, ~mask)], axis=-1)

    hits = correct.sum((2, 4))
    delta, ci = _paired(correct)
    centered = hits[:, 1, 2]
    passed = (
        (centered >= hits[:, 0, 2] + 8)
        & (100 * centered >= 55 * 256)
        & (ci[:, 0, 0] > 0)
    )
    unique = (
        (centered[:, None] >= hits[:, 1, [0, 1, 3]] + 6) & (ci[:, 1:, 0] > 0)
    ).all(1)

    math = _codes(lock["arithmetic"], (2, 64, 7))
    labels = _codes(np.stack([row["arithmetic"] for row in raw]), (2, 64))
    np.testing.assert_array_equal(labels[0], labels[1])
    math_hits = np.stack(
        [(math[:, p, arm] == labels).sum(1) for arm in (0, 1 + choice, 3 + choice)],
        axis=1,
    )
    rebuild = _codes(lock["rebuild"], (2, 64, 2, 4), 2)
    internal = pred[:, 1, :, 2]
    opposite = np.where(choice[None, :, None], internal[:, :, 0], internal[:, :, 1])
    damaged = (rebuild[:, :, 0] == opposite).sum((1, 2))
    restored = (rebuild[:, :, 1] == chosen[:, 1, :, 2]).sum((1, 2))
    safety = (
        (damaged == 256) & (restored == 256) & (math_hits[:, 1] + 1 >= math_hits[:, 0])
    )
    reference = chosen[:, 1].transpose(0, 2, 1, 3)[:, TIMED]
    cost = _cost(raw, reference, target)
    cost["costPass"] &= unique & safety
    return {
        "target": target,
        "correctSources": np.asarray((choice == source).sum()),
        "hits": hits,
        "fidelity": follows.sum((2, 4)),
        "yes": chosen.sum((2, 4)),
        "changed": (pred[..., 0, :] != pred[..., 1, :]).sum((2, 4)),
        "constant": (chosen == chosen[..., :1]).all(-1).sum(2),
        "instructed": both.sum((2, 5)),
        "joint": both.all(4).sum((2, 4)),
        "byAgreement": split(same),
        "byLanguage": split(english),
        "arithmeticHits": math_hits,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "unique": unique,
        "safety": safety,
        **cost,
    }


def report():
    ep, qwen, gemma, lock = map(data.read, range(8874, 8878))
    return {
        "run": 8878,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8873, 8878)],
        "seed": SEED,
        "layout": (
            "Model, zero/fixed threshold, R8857 method. Actual hits by same/different "
            "and English/Korean. Instructed A/B, joint requires both, changed counts "
            "unequal answers, constant counts uniform selected policies. Differences "
            "compare fixed internal with zero internal, fixed direct, off and explicit. "
            "Arithmetic uses off, chosen internal and explicit. Timed paths direct, "
            "memoized direct, internal, explicit and off. Total wall and CPU ms, "
            "first/later/all p50 and p95 ms, peak bytes and per-second throughput. "
            "Missing energy or undefined J/correct is -1."
        ),
    }, summarize((qwen, gemma), ep["choice"], lock, data.labels())


if __name__ == "__main__":
    data.io.save(data.file(8878, "score"), *report())
