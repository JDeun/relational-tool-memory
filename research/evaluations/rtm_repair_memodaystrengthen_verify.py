"""R9102. Audit the fixed-gain write and counterfactual tenant decisions independently."""

import numpy as np
from rtm_repair_memodaygradwrite_verify import _features

equal = np.testing.assert_array_equal


def _join(plan, truth):
    """Follow both observed edges to recover targets independently of hidden states."""
    rng = np.random.default_rng(909701)
    equal(truth, np.stack([rng.permutation(4) for _ in range(64)]) % 2 == 0)
    left, right = plan["left"], plan["right"]
    if (
        left.shape != (2, 64, 2)
        or right.shape != (3, 2, 64, 2, 2)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
    ):
        raise ValueError("Expected two integer edges per statement, tenant and phase")
    equal(left[0], left[1])
    equal(left[:, ::2], left[:, 1::2])
    equal(right[0], right[2])
    equal(right[0, ..., 0], right[1, ..., 0])
    action = np.empty((3, 2, 64, 2), int)
    for p, t, i in np.ndindex(3, 2, 64):
        edges = dict(right[p, t, i])
        tickets = left[t, i]
        if (
            len(edges) != 2
            or set(edges) != set(tickets)
            or set(edges.values()) != {0, 1}
        ):
            raise ValueError("Inconsistent code dispatch")
        action[p, t, i] = [edges[k] for k in tickets]
    direction = action[..., 1] - action[..., 0]
    equal(direction[:, 0], -direction[:, 1])
    equal(direction[:, :, ::2], direction[:, :, 1::2])
    damaged = direction[0, 0] != direction[1, 0]
    equal(damaged[::2].reshape(2, 16).sum(1), [8, 8])
    target = np.stack(
        [row[np.arange(64)[:, None], truth.astype(int)] for row in action[0]]
    )
    equal(target[0], 1 - target[1])
    return direction, damaged, target


def _readouts(obs, raw, policy, sign, damage):
    """Check agreement with the frozen affine projections and both measured signs."""
    width = obs["loc"].shape[1]
    step = np.zeros((2, 2, width + 1))
    step[:, 0, :width] = obs["slopes"][:, :, 0]
    step[:, 0, width] = obs["bias"][:, 0] / 10
    equal(raw["step"], step)
    equal(raw["checks"], np.zeros(4))
    equal(raw["direction"], sign)
    equal(policy["direction"], sign)
    equal(raw["direction"][0, 0] != raw["direction"][1, 0], damage)
    if not (np.isfinite(raw["latency"]).all() and np.all(raw["latency"] > 0)):
        raise ValueError("Missing measured block timing")
    _features(obs, raw, "")
    scores = policy["scores"]
    if scores.shape != (3, 8, 2, 64, 4) or not np.isfinite(scores).all():
        raise ValueError("Incomplete phase, path or report panel")
    equal(scores[0], scores[-1])
    equal(scores[1], np.where(damage[:, None], scores[0, :, ::-1], scores[0]))
    s = sign[..., None]
    a = raw["base"].astype(float)
    f, b = raw["fb"].astype(float).transpose(2, 0, 1)
    equal(scores[:, 0], np.broadcast_to(a, scores[:, 0].shape))
    for path, key in ((1, "adapted"), (2, "initial")):
        if raw[key].shape != (2, 64, 4):
            raise ValueError("Missing measured directions")
        neg, pos = raw[key]
        equal(scores[:, path], np.where(s > 0, pos, neg))
    direct = (a - b + 2 * s * f, a - b + s * f, s * f, s * a, (s * a + s * f) / 2)
    for path, value in enumerate(direct, start=3):
        np.testing.assert_allclose(scores[:, path], value, atol=1e-10, rtol=1e-10)
    pred = scores > 0
    equal(policy["pred"], pred)
    return pred, f


def _bounds(correct):
    """Count all decisions in each policy and weight by the draw multiplicities."""
    per_policy = np.stack(
        [
            np.count_nonzero(correct[..., i : i + 2, :], axis=(-3, -2, -1))
            for i in range(0, 64, 2)
        ],
        axis=-1,
    )
    rng = np.random.default_rng(910105)
    weights = np.stack(
        [np.bincount(rng.choice(32, 32), minlength=32) for _ in range(4096)]
    )
    hits = per_policy @ weights.T
    ordered = np.sort(hits[:, 1:2] - hits, axis=-1)
    bounds = []
    for q in (1, 39):
        i, r = divmod((len(weights) - 1) * q, 40)
        bounds.append(((40 - r) * ordered[..., i] + r * ordered[..., i + 1]) / 40)
    return np.stack(bounds, axis=-1)


def _bands(f, pred, correct):
    result = np.empty((2, 2, 4), int)
    weak = np.abs(f) < 0.25
    for j, mask in enumerate((weak, ~weak)):
        for path in (1, 2):
            pair = pred[0, path][:, mask]
            result[j, path - 1] = (
                mask.sum(),
                np.count_nonzero(pair[0] == pair[1]),
                np.count_nonzero(~correct[0, path][:, mask].any(0)),
                np.count_nonzero(pair != pred[0, 5][:, mask]),
            )
    return result


def check(obs, plan, raw, policy, expected, truth):
    sign, damage, target = _join(plan, truth)
    pred, f = _readouts(obs, raw, policy, sign, damage)
    correct = pred == target
    by_language = np.stack(
        [np.count_nonzero(correct[:, :, :, j::2], axis=(-3, -2, -1)) for j in range(2)],
        axis=-1,
    )
    hits = by_language.sum(-1)
    both = correct.all(2).sum((-2, -1))
    wrong = (~correct.any(2)).sum((-2, -1))
    flipped = (pred[:, :, 0] != pred[:, :, 1]).sum((-2, -1))
    equal(flipped, both + wrong)
    equal(hits, 256 + both - wrong)
    equal(hits[:, 0], np.full(3, 256))
    equal(flipped[:, 0], np.zeros(3))
    for k, values in (("hits", hits), ("both", both), ("flipped", flipped)):
        equal(expected[k], values)
    bands = _bands(f, pred, correct)
    equal(expected["bands"], bands)
    ci = _bounds(correct)
    np.testing.assert_allclose(expected["ci"], ci, atol=1e-10, rtol=0)

    def wins(path):
        return hits[0, 1] >= hits[0, path] + 8 and ci[0, path, 0] > 0

    gates = {
        "useful": both[0, 1] >= both[0, 2] + 8 and hits[0, 1] >= hits[0, 2] - 4,
        "improved": wins(2),
        "unique": all(wins(k) for k in (0, 3, 4, 5, 6, 7)),
    }
    for key, flag in gates.items():
        equal(expected[key], flag)
    return {
        **{key: np.asarray(flag) for key, flag in gates.items()},
        "hitsByLanguage": by_language,
        "bothWrong": wrong,
        "bands": bands,
        "reproduced": np.asarray(True),
    }


def report():
    import rtm_repair_memodaystrengthen_data as data

    ids = range(9097, 9102)
    obs = data.read(9097)
    frozen = data.old.read(9075)
    for key in ("loc", "sd", "slopes", "bias", "mean", "scale", "coef"):
        equal(obs[key], frozen[key])
    equal(obs["slopes"].shape, (2, 1024, 2))
    checked = check(obs, *(data.read(n) for n in range(9098, 9102)), data.labels())
    return {
        "run": 9102,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9075, *ids)],
        "layout": "Frozen coefficients, joins, paired policy intervals, error bands and score restoration. Band rows are weak then other, doubled then initial, counting reports, identical answers, two wrong and tenant disagreements with signed f.",
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodaystrengthen_data as data

    data.io.save(data.file(9102, "verify"), *report())
