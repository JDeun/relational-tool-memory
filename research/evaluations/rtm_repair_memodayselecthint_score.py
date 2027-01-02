"""R8962. Perfect selectors over frozen paths with an optimistic time relaxation."""

import numpy as np
import rtm_repair_memodaypairedhint_data as prior
import rtm_repair_memodayselecthint_data as data


def _fewest(gains, need):
    if need <= 0:
        return 0
    order = np.argsort(-gains, kind="stable")
    enough = np.flatnonzero(np.cumsum(gains[order]) >= need)
    return 1 + int(enough[0]) if len(enough) else -1


def summarize(raw, lock, truth):
    pred = lock["pred"]
    target = truth["target"]
    wall = np.stack([r["wallMs"] for r in raw])
    if (
        pred.shape != (2, 7, 64, 4)
        or target.shape != (64, 4)
        or wall.shape != pred.shape
    ):
        raise ValueError("Expected both backbones on the complete paired workload")
    if (
        not np.isfinite(wall).all()
        or (wall <= 0).any()
        or not all(np.isin(x, [0, 1]).all() for x in (pred, target))
    ):
        raise ValueError("Invalid measurement or decision")
    correct = (pred == target).astype(np.int64)
    hits = correct.sum((2, 3))
    required = hits[:, [0, 1, 2, 6]].max(1) + 6
    ceiling = np.zeros((2, 2, 3), dtype=np.int64)
    for family, arms in enumerate(([3, 4], [3, 4, 6])):
        for i, width in enumerate((8, 4, 1)):
            blocks = correct[:, arms].reshape(2, len(arms), -1, width)
            ceiling[:, family, i] = blocks.sum(-1).max(1).sum(1)
    gain = (correct[:, 3] - correct[:, 4]).sum(2)
    minimum = np.array(
        [_fewest(x, n) for x, n in zip(gain, required - hits[:, 4], strict=True)]
    )
    fastest = np.minimum(wall[:, 3], wall[:, 4]).sum((1, 2))
    upper = 1000 * ceiling[:, 0, 2] / fastest
    early = 1000 * hits[:, 6] / wall[:, 6].sum((1, 2))
    return {
        "ceiling": ceiling,
        "targetHits": required,
        "minPolicies": minimum,
        "bothWrong": 256 - ceiling[:, 0, 2],
        "fastestMs": fastest,
        "maxGoodput": upper,
        "earlyGoodput": early,
        "feasible": (ceiling[:, 0, 2] >= required) & (upper > early),
    }


def report():
    return {
        "run": 8962,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8948, 8955, 8957, 8958, 8959)],
        "layout": "Post hoc upper bound with known targets. Max hits by model, action set (internal or erased, plus early direct), selection per bilingual question, policy, request. Fewest policy edits against erased for six above the best direct count. -1 if impossible. Request-level pointwise fastest time and best answer need not be jointly attainable. Feasible checks only two necessary conditions.",
    }, summarize([prior.read(8957), prior.read(8958)], prior.read(8959), prior.labels())


if __name__ == "__main__":
    data.io.save(data.file(8962, "score"), *report())
