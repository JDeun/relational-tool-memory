"""R6766. Tune mixture fractions only on the archived partial-reset study."""

import numpy as np
import rtm_repair_mixtrust_experts as experts
import rtm_repair_partial_data as old

io, PINS = old.io, old.PINS
REG = "754d810bf4bb062ad27023b0408c0b8c0c171aa7"
WEIGHTS = np.arange(11) / 10
RESETS = np.array([0, 1 / 64, 1 / 16, 1 / 4])
NAMES = ("adaptive", "fixed", "structured257", "factorized", "half")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-mixtrust-{label}.json"


DEST = file(6766, "tune")


def adaptive(like, reset):
    # wi is the structured model's probability before seeing the ith response.
    if (
        like.shape[0] != 2
        or (like <= 0).any()
        or (like > 1).any()
        or not np.isfinite(like).all()
        or not 0 <= reset <= 1
    ):
        raise ValueError("Invalid likelihood or shrinkage")
    result = np.empty(like.shape[1:], float)
    weight = np.full(result.shape[:-1], 0.5)
    for t in range(result.shape[-1]):
        result[..., t] = weight
        left = weight * like[0, ..., t]
        right = (1 - weight) * like[1, ..., t]
        weight = (1 - reset) * (left / (left + right)) + reset / 2
    return result


def choose(prob, weight):
    if not np.isfinite(weight).all() or np.min(weight) < 0 or np.max(weight) > 1:
        raise ValueError("Invalid blend")
    a = np.asarray(weight)[..., None, None]
    mixed = prob[0] * a + prob[1] * (1 - a)
    return (mixed >= mixed.max(-1, keepdims=True) - 1e-12).argmax(-1).astype(np.int8)


def first(v):
    return int(np.flatnonzero(v == v.max())[0])


def report():
    w = io.load(old.DEST, PINS[6760])
    u = io.load(old.file(6761, "predict"), PINS[6761])
    g = io.load(old.file(6762, "score"), PINS[6762])
    prob, like = experts.replay(w["seen"], u["flip"][2], u["reply"][2])
    np.testing.assert_array_equal(choose(prob, 1), u["large"][1])
    np.testing.assert_array_equal(choose(prob, 0), u["new"][2])

    def hits(a):
        return (choose(prob, a) == g["key"]).sum((1, 2, 3, 4))

    fixed = np.stack([hits(x) for x in WEIGHTS])
    dyn = np.stack([hits(adaptive(like, t)) for t in RESETS])
    i = first(fixed[:, [1, 4]].sum(1))
    j = first(dyn[:, [1, 4]].sum(1))
    return {
        "run": 6766,
        "registration": REG,
        "sources": [PINS[k] for k in (6760, 6761, 6762)],
        "layout": "Hits over 13824 service outputs per scenario for 11 constant and 4 adaptive schedules. Select by the sum over global swap and overlap, first tie. Readers scored separately on the same choices as R6761. No newly generated panel used.",
    }, {
        "constantHits": fixed,
        "adaptiveHits": dyn,
        "grid": WEIGHTS,
        "shrinkage": RESETS,
        "fixed": np.asarray(WEIGHTS[i]),
        "reset": np.asarray(RESETS[j]),
        "index": np.asarray([i, j]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
