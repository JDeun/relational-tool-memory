"""R8921. Does selective trust help at the same observation budget?"""

import numpy as np
import rtm_repair_memodaystrength_data as data
import rtm_repair_memodaythin_data as thin

SEED = 892001


def extrema(values, quota):
    """Sharp min and max. State tracks how many soft and hard slots are filled."""
    if (
        values.ndim != 2
        or values.shape[1] != 3
        or values.dtype.kind not in "iu"
        or ((values < 0) | (values > 4)).any()
    ):
        raise ValueError("Expected integer hit counts per four-request policy")
    n = len(values)
    if (
        quota.shape != (3,)
        or quota.dtype.kind not in "iu"
        or np.any(quota < 0)
        or quota.sum() != n
    ):
        raise ValueError("Invalid action counts")
    a, b, c = map(int, quota)
    i, j = np.indices((a + 1, b + 1))
    # Maximize both signed objectives on the same lattice.
    sentinel = -10 * (n + 1)
    best = np.full((2, a + 1, b + 1), sentinel, dtype=np.int64)
    best[:, 0, 0] = 0
    sign = np.array([-1, 1])[:, None, None]
    for k, (soft, hard, erased) in enumerate(values.astype(np.int64), 1):
        new = best + sign * erased
        new[:, 1:] = np.maximum(new[:, 1:], best[:, :-1] + sign * soft)
        new[:, :, 1:] = np.maximum(new[:, :, 1:], best[:, :, :-1] + sign * hard)
        new[:, (k - i - j < 0) | (k - i - j > c)] = sentinel
        best = new
    return -best[0, a, b], best[1, a, b]


def summarize(ep, lock, truth, policy):
    action = policy["action"]
    quota = policy["quota"]
    np.testing.assert_array_equal(quota, np.bincount(action, minlength=3))
    np.testing.assert_array_equal(action, np.array([0, 2, 1])[ep["group"]])
    pred = lock["pred"][:, 3:6]
    target = truth["target"]
    conflict = truth["truth"][..., 0] != truth["truth"][..., 1]
    correct = pred == target[None, None]
    if correct.shape != (2, 3, 64, 4) or not (conflict.sum(-1) == 2).all():
        raise ValueError("Expected paired bilingual four-report design")
    net = correct.sum(-1)
    bounded = np.array([extrema(x.T, quota) for x in net])
    weights = np.stack(
        (
            np.eye(3)[action].T,
            *np.repeat(np.eye(3)[:, :, None], 64, axis=2),
            np.broadcast_to(quota[:, None] / 64, (3, 64)),
        )
    )

    def combine(counts):
        return np.einsum("map,xap->xmp", weights, counts)

    chosen = combine(net)
    gap = chosen[:, :1] - chosen[:, 1:]
    group = gap.reshape(2, 4, 2, 16, 2).sum((2, 4))
    draws = np.random.default_rng(SEED).integers(16, size=(4096, 16))
    samples = group[:, :, draws].sum(-1) / 256
    ci = np.quantile(samples, [0.025, 0.975], axis=-1).transpose(1, 2, 0)
    right = ep["choice"] == truth["source"]
    changed = lock["intervention"][:, :2] == target
    observed, flipped = changed[:, 0], changed[:, 1]
    direction = np.stack([flipped & ~observed, observed & ~flipped], axis=1)
    acted = np.stack(
        [direction[:, :, right == r].sum((2, 3)) for r in (False, True)], axis=1
    )
    return {
        "hits": chosen.sum(-1),
        "conflict": combine((correct & conflict).sum(-1)).sum(-1),
        "byGroup": np.stack(
            [net[:, :, ep["group"] == g].sum(-1) for g in range(3)], axis=1
        ),
        "sourceHits": np.bincount(ep["group"][right], minlength=3),
        "delta": gap.sum(-1) / 256,
        "ci": ci,
        "minimum": bounded[:, 0],
        "maximum": bounded[:, 1],
        "flip": acted,
        "passed": ((gap.sum(-1) >= 4) & (ci[..., 0] > 0)).all(-1),
    }


def report():
    return {
        "run": 8921,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8913, 8914, 8917, 8920)],
        "seed": SEED,
        "layout": "Hits and conflicts by assigned, soft, hard, erased, randomized quota expectation. ByGroup is group then action. Delta and CI compare assigned with others. Flip gives gains and losses after reversing own belief among wrong then right source selections. Fixed-count extrema are post hoc bounds, not an achievable router.",
    }, summarize(thin.read(8914), thin.read(8917), thin.labels(), data.read(8920))


if __name__ == "__main__":
    data.io.save(data.file(8921, "score"), *report())
