"""R8899. Does cache-based report filtering improve the answer and its cost?"""

import numpy as np
import rtm_repair_memodayvalve_data as data
from rtm_repair_memodaybulletin_score import _cost as _sequential
from rtm_repair_memodayonestate_score import _codes

SEED = 889405
TIMED = (0, 2, 5, 6, 4)


def _paired(correct):
    """Preserve both languages and the four report pairs in every family."""
    families = correct.reshape(2, 32, 2, 10, 4).sum((2, 4))
    diffs = families[:, :, 5:6] - families[:, :, [2, 0, 6, 4]]
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    samples = diffs[:, draws].sum(2) / 256
    ci = np.moveaxis(np.quantile(samples, (0.025, 0.975), axis=1), 0, -1)
    return diffs.sum(1) / 256, ci


def _cost(raw, reference, target, eligible):
    """Reuse R8878 measurements. The second path here is unfiltered internal."""
    stats = _sequential(raw, reference, target)
    del stats["memoPass"], stats["memoDrift"]
    hits, wall, peak = stats["timedHits"], stats["wallMs"], stats["peak"]
    p95 = stats["wallQuantile"][:, :, 2, 1]
    per_hit = stats["joulesPerCorrect"]
    counters = np.stack([r["mJ"] for r in raw])
    mj = (counters[..., 1] - counters[..., 0]).sum(-1)
    # Replace R8878's two-direct-path test with the registered direct comparison.
    stats["costPass"] = (
        eligible
        & (stats["drift"] == 0).all(1)
        & (hits[:, 2] * wall[:, 0] > hits[:, 0] * wall[:, 2])
        & (p95[:, 2] <= p95[:, 0])
        & (peak[:, 2] <= peak[:, 0])
        & (per_hit[:, [0, 2]] > 0).all(1)
        & (mj[:, 2] * hits[:, 0] <= mj[:, 0] * hits[:, 2])
    )
    costs = np.stack((wall, p95, peak, stats["goodput"], per_hit), axis=-1)
    change = costs[:, 2] - costs[:, 1]
    change[(per_hit[:, 1:3] < 0).any(1), -1] = -1
    stats["filterDelta"] = change
    return stats


def summarize(raw, choice, lock, truth):
    choice = _codes(choice, (64,), 2)
    source = _codes(truth["source"], (64,), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    target = _codes(truth["target"], (64, 4), 2)
    p = np.arange(64)
    np.testing.assert_array_equal(target, reports[p, :, source])
    if not (
        np.sort(2 * reports[..., 0] + reports[..., 1], axis=1) == np.arange(4)
    ).all():
        raise ValueError("Expected all four report pairs per policy")
    pred = _codes(lock["pred"], (2, 64, 10, 2, 4), 2)
    chosen = np.where(choice[None, :, None, None], pred[..., 1, :], pred[..., 0, :])
    correct = chosen == target[None, :, None]
    follows = chosen == reports[p, :, choice][None, :, None]
    both = pred == reports.transpose(0, 2, 1)[None, :, None]
    joint = both.all(3)
    same = (reports[..., 0] == reports[..., 1])[None, :, None]
    english = (p % 2 == 0)[None, :, None, None]
    conflict = (joint & ~same).sum((1, 3))

    def split(mask):
        return np.stack([(correct & m).sum((1, 3)) for m in (mask, ~mask)], axis=-1)

    route = _codes(lock["route"], (2, 64, 7), 2)
    route_hits = (route[:, :, 1:5].reshape(2, 64, 2, 2) == np.arange(2)).sum((1, 3))
    rebuild = _codes(lock["rebuild"], (2, 64, 2, 4), 2)
    opposite = np.where(choice[None, :, None], pred[:, :, 5, 0], pred[:, :, 5, 1])
    damaged = (rebuild[:, :, 0] == opposite).sum((1, 2))
    restored = (rebuild[:, :, 1] == chosen[:, :, 5]).sum((1, 2))
    math = _codes(lock["arithmetic"], (2, 64, 7))
    labels = _codes(np.stack([r["arithmetic"] for r in raw]), (2, 64))
    np.testing.assert_array_equal(labels[0], labels[1])
    math_hits = np.stack(
        [(math[:, p, arm] == labels).sum(1) for arm in (0, 1 + choice, 3 + choice)],
        axis=1,
    )
    safety = (
        (damaged == 256) & (restored == 256) & (math_hits[:, 1] + 1 >= math_hits[:, 0])
    )
    hits = correct.sum((1, 3))
    delta, ci = _paired(correct)
    passed = (
        safety
        & (route_hits[:, 0] >= 124)
        & (conflict[:, 5, None] >= conflict[:, [2, 8]] + 12).all(1)
        & (hits[:, 5] >= hits[:, 2] + 8)
        & (ci[:, 0, 0] > 0)
    )
    unique = ((hits[:, 5, None] >= hits[:, [0, 6, 4]] + 6) & (ci[:, 1:, 0] > 0)).all(1)
    reference = chosen.transpose(0, 2, 1, 3)[:, TIMED]
    return {
        "target": target,
        "correctSources": np.asarray((choice == source).sum()),
        "hits": hits,
        "fidelity": follows.sum((1, 3)),
        "yes": chosen.sum((1, 3)),
        "changed": (pred[..., 0, :] != pred[..., 1, :]).sum((1, 3)),
        "joint": joint.sum((1, 3)),
        "conflictJoint": conflict,
        "instructed": both.sum((1, 4)),
        "byAgreement": split(same),
        "byLanguage": split(english),
        "routeHits": route_hits,
        "arithmeticHits": math_hits,
        "damagedMatch": damaged,
        "restoredMatch": restored,
        "delta": delta,
        "ci": ci,
        "passed": passed,
        "unique": unique,
        "safety": safety,
        **_cost(raw, reference, target, unique & safety),
    }


def report():
    ep, qwen, gemma, lock = map(data.read, range(8895, 8899))
    return {
        "run": 8899,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8894, 8899)],
        "seed": SEED,
        "layout": (
            "Model by R8898 method. Route hits count both instructions for internal "
            "and explicit. Conflict joint counts both correct on disagreeing reports. "
            "Subgroups same/different and English/Korean. Arithmetic off, internal, "
            "explicit. Paired differences compare filtered internal with unfiltered "
            "internal, direct, filtered explicit and filtered off. Timed paths direct, "
            "unfiltered internal, filtered internal, filtered explicit, filtered off. "
            "First/later/all p50 and p95 ms. Filter delta subtracts unfiltered internal "
            "from filtered internal for total ms, p95 ms, peak bytes, correct/s and "
            "J/correct. Unavailable energy or derived energy change is -1."
        ),
    }, summarize((qwen, gemma), ep["choice"], lock, data.labels())


if __name__ == "__main__":
    data.io.save(data.file(8899, "score"), *report())
