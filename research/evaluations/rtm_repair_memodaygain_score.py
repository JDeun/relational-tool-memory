"""R8605. Grade the fixed queues and perturb arrival order separately."""

import numpy as np
import rtm_repair_memodaygain_cost as cost
import rtm_repair_memodaygain_data as data
from rtm_repair_memodaygain_grade import SEED, grade
from rtm_repair_memodaygain_policy import allocate
from rtm_repair_memodaygain_text import bank
from rtm_repair_memodayscope_score import diagnostic, difference, stack
from rtm_repair_memodayselect_policy import DIRECT

QUEUES = 860504
# Counterfactual endpoints of a queue choice. Columns are main, random,
# uncertain, error, direct F, and direct F on the main intervention's requests.
CHOICES = (0, 2, 15, 21, 10, 20)


def arrival(single, utility, pred, target):
    """Keep the text/order fixed, then vary only the competing requests."""
    rng = np.random.default_rng(QUEUES)
    out = []
    one = (pred[:, [1, 1, 1, 1, 25, 25]] == target).mean(-1)
    both = (pred[:, [16, 16, 16, 16, 17, 17]] == target).mean(-1)
    for _ in range(64):
        idx = rng.permutation(256)
        seen = allocate(single[:, :, idx], utility[:, :, idx])[:, CHOICES]
        selected = np.where(seen, both[:, :, idx], one[:, :, idx])
        out.append(selected.mean((0, 2)))
    return np.stack(out)


def flips(pred, target):
    """Count only changes in correctness after rereading, including day writes."""
    before = pred[:, [1, 1, 1, 1, 25, 25]] == target
    after = pred[:, CHOICES] == target
    return {
        "fixed": (~before & after).sum((2, 3)),
        "broken": (before & ~after).sum((2, 3)),
        "singleWrong": (~before).sum((2, 3)),
        "finalWrong": (~after).sum((2, 3)),
    }


def uniform(pred, target, order):
    """Joint success under independent two-of-eight draws in each queue."""
    ids = np.argsort(order).reshape(-1, 4)
    i, j = ids[:, :2].ravel(), ids[:, 2:].ravel()
    a = (pred[:, :, 1] == target).astype(float)
    b = (pred[:, :, 16] == target).astype(float) - a
    marg = a + b / 4
    joint = marg[:, :, i] * marg[:, :, j]
    # In a shared queue P(both reread) is 1/28 instead of 1/16.
    joint += (i // 8 == j // 8)[:, None] * (1 / 28 - 1 / 16) * b[:, :, i] * b[:, :, j]
    return np.stack((marg.mean((1, 2, 3)), joint.mean((1, 2, 3))), axis=1)


def report():
    order = np.random.default_rng(data.SHUFFLE).permutation(256)
    np.testing.assert_array_equal(data.read(8600)["prompts"], np.asarray(bank())[order])
    frozen = data.read(8604)
    pred = frozen["prediction"]
    out = grade(pred, data.read(8601)["test"], order)
    target = out["target"]
    out.update(difference(pred, target))
    out.update(stack([flips(p, target) for p in pred]))
    out["bestDirect"] = np.asarray(DIRECT)[out["rate"][:, :, DIRECT].argmax(-1)]
    out["uniform"] = uniform(pred, target, order)
    out["mismatch"] = frozen["mismatch"]
    rows, stats, queues = [], [], []
    for j, n in enumerate((8602, 8603)):
        raw = data.read(n)
        row = diagnostic({**raw, "fitSeconds": None}, pred[j, :, 0])
        del row["seconds"]  # All heads fitted upstream.
        rows.append(row)
        stats.append(cost.summarize(raw, target, ~frozen["mismatch"][j].any(0)))
        queues.append(
            arrival(frozen["single"][j], frozen["utility"][j], pred[j], target)
        )
    out.update(stack(rows))
    out.update({"cost_" + k: v for k, v in stack(stats).items()})
    out["queues"] = np.stack(queues)
    return {
        "run": 8605,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8600, 8605)],
        "models": data.MODELS,
        "arms": data.ARMS + data.AUX,
        "timed": data.TIMED,
        "contrast": (
            "single",
            "random",
            "bestDirect",
            "off",
            "noEpisode",
            "noRelation",
            "proxy",
            "matched",
            "maskF",
            "uncertain",
            "errorPriority",
            "directRetrained",
            "directRetrainedMaskF",
        ),
        "changes": CHOICES,
        "timedComparisons": cost.COMPARISONS,
        "seeds": (SEED, QUEUES, cost.SEED),
        "layout": "Paired resampling is conditional on the fixed request queues. Additional 64 shuffled queues use the same held-out predictions, not new draws of policies. Throughput measures only first-seed timed requests.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8605, "score"), *report())
