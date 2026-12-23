"""R8619. Cost of declining a second view and accuracy under the same budget."""

import numpy as np
import rtm_repair_memodaystop_cost as cost
import rtm_repair_memodaystop_data as data
from rtm_repair_memodayscope_score import diagnostic, difference, stack
from rtm_repair_memodayselect_policy import DIRECT
from rtm_repair_memodaystop_grade import SEED, grade
from rtm_repair_memodaystop_policy import allocate
from rtm_repair_memodaystop_text import bank

QUEUES = 861904


def arrival(first, utility, pred, target):
    """Vary just the order in which these same requests compete for slots."""
    rng = np.random.default_rng(QUEUES)
    result = []
    before = (pred[:, 1] == target).mean(-1)
    after = (pred[:, 16] == target).mean(-1)
    for _ in range(64):
        ix = rng.permutation(256)
        masks = allocate(first[:, :, ix], utility[:, :, ix])[:, [0, 24]]
        hits = np.where(masks, after[:, None, ix], before[:, None, ix])
        result.append([*hits.mean((0, 2)), masks[:, 0].sum(-1).mean()])
    return np.stack(result)


def split(pred, mask, utility, target):
    """Reread, dropped by threshold, and outside the original two slots."""
    a, b = mask[:, 0], mask[:, 24]
    if (a & ~b).any():
        raise ValueError("Voluntary reruns must be a subset of the fixed selection")
    buckets = np.stack((a, b & ~a, ~b), axis=1)
    first, second = (pred[:, k] == target for k in (1, 16))
    fixed = ~first & second
    broken = first & ~second

    def count(x):
        return (buckets[..., None] & x[:, None]).sum((-2, -1))

    return {
        "rechecked": mask.sum(-1),
        "bucketSize": buckets.sum(-1),
        "netEstimate": np.where(buckets, utility[:, 0, None, :, 0], 0).sum(-1),
        "wouldFix": count(fixed),
        "wouldBreak": count(broken),
        "batches": np.stack(
            [(a.reshape(3, 32, 8).sum(2) == k).sum(1) for k in range(3)], axis=1
        ),
    }


def economy(s):
    return (
        (5 * s["rechecked"][:, :, 0].sum(1) <= 4 * s["rechecked"][:, :, 24].sum(1))
        & (s["cost_wallSum"][:, 0] <= 0.95 * s["cost_wallSum"][:, 3])
        & (s["cost_joulesPerCorrect"][:, 0] <= 0.95 * s["cost_joulesPerCorrect"][:, 3])
        & s["nonInferior"]
        & s["cost_valid"][:, [0, 3]].all(1)
    )


def report():
    order = np.random.default_rng(data.SHUFFLE).permutation(256)
    np.testing.assert_array_equal(data.read(8614)["prompts"], np.asarray(bank())[order])
    frozen = data.read(8618)
    pred = frozen["prediction"]
    out = grade(pred, data.read(8615)["test"], order)
    target = out["target"]
    out.update(difference(pred, target))
    out["bestDirect"] = np.asarray(DIRECT)[out["rate"][:, :, DIRECT].argmax(-1)]
    out["mismatch"] = frozen["mismatch"]
    rows, stats, queues = [], [], []
    for j, n in enumerate((8616, 8617)):
        raw = data.read(n)
        row = diagnostic({**raw, "fitSeconds": None}, pred[j, :, 0])
        del row["seconds"]
        row.update(split(pred[j], frozen["mask"][j], frozen["utility"][j], target))
        rows.append(row)
        stats.append(cost.summarize(raw, target, ~frozen["mismatch"][j].any(0)))
        queues.append(
            arrival(frozen["single"][j], frozen["utility"][j], pred[j], target)
        )
    out.update(stack(rows))
    out.update({"cost_" + k: v for k, v in stack(stats).items()})
    out["queues"] = np.stack(queues)
    out["saves"] = economy(out)
    return {
        "run": 8619,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8614, 8619)],
        "models": data.MODELS,
        "arms": data.ARMS + data.AUX,
        "timed": data.TIMED,
        "seeds": (SEED, QUEUES),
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
            "fixedTwo",
            "independentF",
        ),
        "layout": "Conditional paired family/order resampling. Bucket sizes count notices kept, skipped, outside top two. Predicted gains are sums. Fixes and losses count notice-order pairs. Queue sensitivity has adaptive, fixed accuracy, mean adaptive budget. First-seed timings only.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8619, "score"), *report())
