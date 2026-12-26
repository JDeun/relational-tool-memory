"""R8589. Grade the fixed queues and perturb arrival order separately."""

import numpy as np
import rtm_repair_memodayselect_cost as cost
import rtm_repair_memodayselect_data as data
from rtm_repair_memodayrank_grade import grade
from rtm_repair_memodayscope_score import diagnostic, difference, stack
from rtm_repair_memodayselect_policy import DIRECT, allocate
from rtm_repair_memodayselect_text import bank

SEED = 858903
QUEUES = 858904
# Counterfactual endpoints of a queue choice. Columns are main, random,
# most confident, direct F, and direct F on the main intervention's requests.
CHOICES = (0, 2, 15, 10, 20)


def arrival(single, pred, target):
    """Keep the text/order fixed, then vary only the competing requests."""
    rng = np.random.default_rng(QUEUES)
    out = []
    one = (pred[:, [1, 1, 1, 21, 21]] == target).mean(-1)
    both = (pred[:, [16, 16, 16, 17, 17]] == target).mean(-1)
    for _ in range(64):
        idx = rng.permutation(256)
        seen = allocate(single[:, :, idx])[:, CHOICES]
        selected = np.where(seen, both[:, :, idx], one[:, :, idx])
        out.append(selected.mean((0, 2)))
    return np.stack(out)


def flips(pred, target):
    """Count only changes in correctness after rereading, including day writes."""
    before = pred[:, [1, 1, 1, 21, 21]] == target
    after = pred[:, CHOICES] == target
    return {
        "fixed": (~before & after).sum((2, 3)),
        "broken": (before & ~after).sum((2, 3)),
        "singleWrong": (~before).sum((2, 3)),
        "finalWrong": (~after).sum((2, 3)),
    }


def report():
    order = np.random.default_rng(data.SHUFFLE).permutation(256)
    np.testing.assert_array_equal(data.read(8584)["prompts"], np.asarray(bank())[order])
    frozen = data.read(8588)
    pred = frozen["prediction"]
    out = grade(pred, data.read(8585)["test"], order, seed=SEED)
    target = out["target"]
    out.update(difference(pred, target))
    out.update(stack([flips(p, target) for p in pred]))
    out["bestDirect"] = np.asarray(DIRECT)[out["rate"][:, :, DIRECT].argmax(-1)]
    out["mismatch"] = frozen["mismatch"]
    rows, stats, queues = [], [], []
    for j, n in enumerate((8586, 8587)):
        raw = data.read(n)
        rows.append(diagnostic(raw, pred[j, :, 0]))
        stats.append(cost.summarize(raw, target, ~frozen["mismatch"][j].any(0)))
        queues.append(arrival(frozen["single"][j], pred[j], target))
    out.update(stack(rows))
    out.update({"cost_" + k: v for k, v in stack(stats).items()})
    out["queues"] = np.stack(queues)
    return {
        "run": 8589,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8584, 8589)],
        "models": data.MODELS,
        "arms": data.ARMS,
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
        ),
        "changes": CHOICES,
        "timedComparisons": cost.COMPARISONS,
        "seeds": (SEED, QUEUES, cost.SEED),
        "layout": "Paired resampling is conditional on the fixed request queues. Additional 64 shuffled queues use the same held-out predictions, not new draws of policies. Throughput measures only first-seed timed requests.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8589, "score"), *report())
