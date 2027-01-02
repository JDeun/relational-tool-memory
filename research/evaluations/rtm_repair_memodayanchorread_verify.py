"""R8933. Recount conditional edits, intervention sensitivity and serving costs."""

import numpy as np
import rtm_repair_memodayanchorread_data as data
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _percentile
from rtm_repair_memodaythin_verify import SHAPE, _cost, _decode, evidence

eq = np.testing.assert_array_equal
EDITED = 3


def _paired(right):
    """Recount each family across both tasks, then apply bootstrap frequencies."""
    blocks = np.zeros((16, 7), dtype=np.int64)
    for policy in range(64):
        blocks[(policy % 32) // 2] += right[:, policy].sum(1)
    differences = blocks[:, EDITED, None] - blocks
    draws = np.random.default_rng(892707).integers(16, size=(4096, 16))
    freq = np.stack([np.bincount(row, minlength=16) for row in draws])
    rates = np.sort((freq @ differences).T, axis=1) / 256
    intervals = [[_percentile(row, q) for q in (0.025, 0.975)] for row in rates]
    return differences.sum(0) / 256, np.array(intervals)


def _triggers(gates, right):
    if (
        gates.shape != SHAPE
        or gates.dtype.kind not in "biu"
        or not np.isin(gates, (0, 1)).all()
    ):
        raise ValueError("Expected a binary gate for every measured request")
    totals = np.zeros(3, dtype=np.int64)
    for i, j in np.argwhere(gates[EDITED]):
        totals[0] += 1
        if right[EDITED, i, j] != right[4, i, j]:
            totals[1 if right[EDITED, i, j] else 2] += 1
    return totals


def audit(raw, lock, group, truth):
    pred, trials = _decode(raw, lock)
    right = pred == truth["target"]
    hits = np.count_nonzero(right, axis=(1, 2))
    by_group = np.zeros((7, 3), dtype=np.int64)
    for i, g in enumerate(group):
        by_group[:, g] += right[:, i].sum(1)

    changed = np.array([np.count_nonzero(test != pred[EDITED]) for test in trials])
    original, own, other, restored = trials
    same = truth["truth"][..., 0] == truth["truth"][..., 1]
    sensitivity = np.array(
        [np.count_nonzero(own[m] != original[m]) for m in (~same, same)]
    )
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
    del cost["efficient"]
    ms = cost["wallMs"]

    def wins(k, minimum=6):
        return hits[EDITED] - hits[k] >= minimum and ci[k, 0] > 0

    def faster(k):
        return hits[EDITED] * ms[k] > hits[k] * ms[EDITED]

    # Exact rerun agreement makes comparisons to the rerun equivalent to
    # comparisons to the measured response for the other task and restoration.
    safety = (
        np.array_equal(original, pred[EDITED])
        and np.count_nonzero(other != original) <= 2
        and np.array_equal(restored, original)
        and math_changed == 0
    )
    passed = safety and sensitivity[0] >= 32 and wins(0) and wins(5)
    edit = wins(4, 4)
    strong = passed and edit and matched and all(wins(k) and faster(k) for k in (1, 2))
    return {
        "hits": hits,
        "byGroup": by_group,
        "changed": changed,
        "sensitivity": sensitivity,
        "gateCounts": _triggers(raw["timedGate"], right),
        "arithmeticHits": (math == raw["arithmetic"][:, None]).sum(0),
        "arithmeticChanged": np.int64(math_changed),
        "externalChanged": np.int64(np.count_nonzero(pred[6] != pred[EDITED])),
        "delta": delta,
        "ci": ci,
        "safety": safety,
        "passed": passed,
        "edit": edit,
        "strong": strong,
        "unique": strong and external and wins(6) and faster(6),
        **cost,
    }


def verify(obs, ep, raw, lock, truth, score):
    evidence(obs, ep, truth)
    eq(raw[0]["arithmetic"], raw[1]["arithmetic"])
    rows = []
    for i in range(2):
        frozen = {k: lock[k][i] for k in ("pred", "intervention")}
        rows.append(audit(raw[i], frozen, ep["group"], truth))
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
    obs, ep, qwen, gemma, lock, score = map(data.read, range(8927, 8933))
    checked = verify(obs, ep, (qwen, gemma), lock, data.labels(), score)
    flags = ("safety", "passed", "edit", "strong", "unique")
    return {
        "run": 8933,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8927, 8933)],
        "layout": (
            "Independent replay of signed decisions, source changes, conditional "
            "corrections and losses, matched family effects and serving costs."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{k: checked[k] for k in flags},
    }


if __name__ == "__main__":
    data.io.save(data.file(8933, "verify"), *report())
