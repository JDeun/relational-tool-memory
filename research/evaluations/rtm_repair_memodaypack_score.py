"""R8598. Full-request costs and the exploratory nine-reader comparison."""

from collections import Counter

import numpy as np
import rtm_repair_memodaypack_cost as cost
import rtm_repair_memodaypack_data as data
import rtm_repair_memodaypack_grade as grade
from rtm_repair_memodayscope_score import stack


def previous(lengths, mask):
    """Reconstruct earlier forward counts under the recorded length batching rule."""

    def count(x):
        return sum((n + 7) // 8 for n in Counter(x).values())

    result = []
    for (a, b), rows in zip(
        lengths.reshape(32, 8, 2).transpose(0, 2, 1), mask, strict=True
    ):
        result.append(
            [
                count(a) + count(b[rows[0]]),
                count(a) + count(b[rows[1]]),
                count([*a, *b]),
                count(a),
            ]
        )
    return np.array(result)


def report():
    frozen = data.prior.read(8588)
    order = np.random.default_rng(858401).permutation(256)
    out = grade.grade(frozen, data.prior.read(8585)["test"], order)
    locked = data.read(8597)
    out["mismatch"] = locked["mismatch"]
    out["splitMismatch"] = locked["splitMismatch"]
    stats = []
    for j in (0, 1):
        raw = data.read(8595 + j)
        info = cost.summarize(raw, out["target"], locked["mismatch"][j] == 0)
        info["priorCalls"] = previous(
            raw["lengths"], data.prior.read(8586 + j)["timedMask"]
        )
        info["sameLength"] = np.sum(raw["lengths"][:, 0] == raw["lengths"][:, 1])
        info["tokenCount"] = raw["lengths"].sum()
        stats.append(info)
    out.update({"cost_" + k: v for k, v in stack(stats).items()})
    return {
        "run": 8598,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8585, 8586, 8587, 8588, 8595, 8596, 8597)],
        "arms": data.ARMS,
        "readers": grade.ARMS,
        "seeds": (grade.SEED, cost.SEED),
        "comparisons": cost.COMPARISONS,
        "layout": "Accuracy among ten paired readers is secondary and uses the original three seeds. Timing first seed only. priorCalls is an extra reconstruction using lengths from the new run and archived prior masks.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8598, "score"), *report())
