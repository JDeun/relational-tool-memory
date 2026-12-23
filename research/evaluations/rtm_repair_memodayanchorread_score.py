"""R8932. Score conditional edits, source interventions and serving resources."""

import numpy as np
import rtm_repair_memodayanchorread_data as data
from rtm_repair_memodayonestate_score import _codes
from rtm_repair_memodaythin_score import _arithmetic, _cost

SEED = 892707
MEAN, SINGLE, LATE, CONDITIONAL, SKIP, ERASED, EXTERNAL = range(7)


def _paired(correct):
    # Each family contains both languages in each of the two tasks.
    family = correct.reshape(2, 7, 2, 16, 2, 4).sum((2, 4, 5))
    gain = family[:, CONDITIONAL, None] - family
    draws = np.random.default_rng(SEED).integers(16, size=(4096, 16))
    rates = gain[:, :, draws].sum(-1) / 256
    interval = np.quantile(rates, (0.025, 0.975), axis=-1)
    return gain.sum(-1) / 256, np.moveaxis(interval, 0, -1)


def _gate_counts(raw, correct):
    masks = []
    for row in raw:
        gate = row["timedGate"]
        if (
            gate.shape != (7, 64, 4)
            or gate.dtype.kind not in "biu"
            or ((gate < 0) | (gate > 1)).any()
        ):
            raise ValueError("Expected binary edit indicators per request")
        masks.append(gate[CONDITIONAL].astype(bool))
    active = np.stack(masks)
    baseline = correct[:, SKIP]
    edited = correct[:, CONDITIONAL]
    return np.stack(
        (active, active & ~baseline & edited, active & baseline & ~edited), axis=1
    ).sum((2, 3))


def summarize(raw, ep, lock, truth):
    if len(raw) != 2:
        raise ValueError("Expected both backbones")
    source = _codes(truth["source"], (64,), 2)
    choice = _codes(ep["choice"], (64,), 2)
    group = _codes(ep["group"], (64,), 3)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    target = _codes(truth["target"], (64, 4), 2)
    np.testing.assert_array_equal(target, reports[np.arange(64), :, source])
    if not (np.sort(reports @ [2, 1], axis=1) == np.arange(4)).all():
        raise ValueError("Expected all four polarity pairs per policy")
    pred = _codes(lock["pred"], (2, 7, 64, 4), 2)
    intervention = _codes(lock["intervention"], (2, 4, 64, 4), 2)
    correct = pred == target
    hits = correct.sum((2, 3))
    by_group = np.stack(
        [correct[:, :, group == g].sum((2, 3)) for g in range(3)], axis=-1
    )
    changed = (intervention != pred[:, CONDITIONAL, None]).sum((2, 3))
    diagnostic = intervention != intervention[:, :1]
    conflict = reports[..., 0] != reports[..., 1]
    sensitivity = np.stack(
        [diagnostic[:, 1, mask].sum(1) for mask in (conflict, ~conflict)], axis=-1
    )
    arithmetic_hits, arithmetic_changed = _arithmetic(raw)
    safety = (
        (changed[:, 0] == 0)
        & (changed[:, 2] <= 2)
        & (changed[:, 3] == 0)
        & (diagnostic[:, 2].sum((1, 2)) <= 2)
        & ~diagnostic[:, 3].any((1, 2))
        & (arithmetic_changed == 0)
    )
    delta, ci = _paired(correct)
    gain = hits[:, CONDITIONAL, None] - hits
    wins = (gain >= 6) & (ci[..., 0] > 0)
    passed = safety & wins[:, MEAN] & wins[:, ERASED] & (sensitivity[:, 0] >= 32)
    edit = (gain[:, SKIP] >= 4) & (ci[:, SKIP, 0] > 0)

    # R8918 uses the same arm indices for comparing resources. R8932 also
    # requires strictly more correct answers per second at each comparison.
    cost, matched, external = _cost(raw, hits)
    del cost["efficient"]
    wall = cost["wallMs"]
    faster = hits[:, CONDITIONAL, None] * wall > hits * wall[:, CONDITIONAL, None]
    better = wins & faster
    strong = passed & edit & matched & better[:, SINGLE] & better[:, LATE]
    return {
        "hits": hits,
        "byGroup": by_group,
        "sourceHits": np.asarray((choice == source).sum()),
        "changed": changed,
        "sensitivity": sensitivity,
        "gateCounts": _gate_counts(raw, correct),
        "arithmeticHits": arithmetic_hits,
        "arithmeticChanged": arithmetic_changed,
        "externalChanged": (pred[:, EXTERNAL] != pred[:, CONDITIONAL]).sum((1, 2)),
        "delta": delta,
        "ci": ci,
        "safety": safety,
        "passed": passed,
        "edit": edit,
        "strong": strong,
        "unique": strong & external & better[:, EXTERNAL],
        **cost,
    }


def report():
    ep, qwen, gemma, lock = map(data.read, range(8928, 8932))
    return {
        "run": 8932,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8927, 8932)],
        "seed": SEED,
        "layout": (
            "Paths are prior mean, single, late, conditional, skip, erased, external. "
            "Groups are checked, uncertain, stable. Changed compares observed, own flip, "
            "other flip and restored to timed conditional. Sensitivity counts own changes "
            "from observed on conflicts then agreements. Gate counts are triggers, "
            "corrections and losses against skip within triggers. Differences are "
            "conditional minus each path, resampling paired bilingual task families. "
            "Wall totals and request p95 use ms, peaks use extra bytes, goodput counts "
            "correct per second. Device J per correct is -1 if unavailable."
        ),
    }, summarize([qwen, gemma], ep, lock, data.labels())


if __name__ == "__main__":
    data.io.save(data.file(8932, "score"), *report())
