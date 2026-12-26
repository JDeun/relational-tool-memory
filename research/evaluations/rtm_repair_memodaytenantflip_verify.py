"""R9080. Reconstruct linked records, actions, both-tenant outcomes and intervals."""

import numpy as np

equal = np.testing.assert_array_equal


def _bounds(correct):
    """Resample whole policies with both languages, all reports and both tenants."""
    support = []
    for i in range(0, 64, 2):
        support.append(np.count_nonzero(correct[..., i : i + 2, :], axis=(-3, -2, -1)))
    rng = np.random.default_rng(907905)
    weights = np.stack(
        [np.bincount(rng.choice(32, size=32), minlength=32) for _ in range(4096)]
    )
    sampled = np.stack(support, axis=-1) @ weights.T
    diff = np.sort(sampled[:, 1:2] - sampled, axis=-1)
    endpoints = []
    for numer in (1, 39):
        row, rem = divmod((len(weights) - 1) * numer, 40)
        endpoints.append(((40 - rem) * diff[..., row] + rem * diff[..., row + 1]) / 40)
    return np.stack(endpoints, axis=-1)


def _preserved(probes):
    if (
        probes.shape != (24, 4)
        or not np.isfinite(probes).all()
        or np.any(probes[:, 1] < 0)
    ):
        raise ValueError("Invalid general probes")
    equal(probes[:, 0], np.zeros(24))
    return (
        probes[:, 1].mean() <= 0.02
        and np.count_nonzero(probes[:, 2] != probes[:, 3]) <= 1
    )


def _join(plan, truth):
    """Follow the two observed links for each statement, not a stored sign."""
    rng = np.random.default_rng(907501)
    equal(truth, np.stack([rng.permutation(4) for _ in range(64)]) % 2 == 0)
    left, right = plan["left"], plan["right"]
    if (
        left.shape != (2, 64, 2)
        or right.shape != (3, 2, 64, 2, 2)
        or left.dtype.kind not in "iu"
        or right.dtype.kind not in "iu"
    ):
        raise ValueError("Expected two code lookups and two integer records per phase")
    equal(left[0], left[1])
    equal(left[:, ::2], left[:, 1::2])
    equal(right[0], right[-1])
    equal(right[0, ..., 0], right[1, ..., 0])
    direction = np.empty((3, 2, 64), dtype=int)
    target = np.empty((2, 64, 4), dtype=int)
    for phase, tenant, i in np.ndindex(3, 2, 64):
        bridge = left[tenant, i]
        action = dict(right[phase, tenant, i])
        if (
            len(action) != 2
            or set(bridge) != set(action)
            or set(action.values()) != {0, 1}
        ):
            raise ValueError("Broken intermediate-code join")
        direction[phase, tenant, i] = int(action[bridge[1]]) - int(action[bridge[0]])
        if phase == 0:
            target[tenant, i] = [action[bridge[int(bit)]] for bit in truth[i]]
    equal(target[1], 1 - target[0])
    equal(direction[:, 0], -direction[:, 1])
    equal(direction[:, :, ::2], direction[:, :, 1::2])
    damaged = direction[0, 0] != direction[1, 0]
    equal(damaged[::2].reshape(2, 16).sum(-1), [8, 8])
    return target, direction, damaged


def _scores(obs, raw, scores, orientation, damaged):
    if scores.shape != (3, 7, 2, 64, 4) or not np.isfinite(scores).all():
        raise ValueError("Incomplete policy score table")
    if raw["checks"].size == 0 or np.any(raw["checks"] != 0):
        raise ValueError("Missing or mismatched full-path check")
    equal(raw["direction"], orientation)
    equal(raw["scores"], scores[:, 1:3].swapaxes(1, 2))
    equal(scores[0], scores[2])
    # Contamination exchanges the effective relation of the tenants. Outputs
    # should exchange only on the affected policies, with no other changes.
    swapped = np.where(damaged[:, None], scores[0, :, ::-1], scores[0])
    equal(scores[1], swapped)
    base = raw["base"].astype(float)
    if base.shape != (64, 4):
        raise ValueError("Expected one base result per report")
    equal(scores[:, 0], np.broadcast_to(base, scores[:, 0].shape))
    early = np.empty((64, 4, 2))
    for lang in range(2):
        st = raw["states"][lang::2].astype(float)
        z = (st - obs["loc"][lang]) / obs["sd"][lang]
        early[lang::2] = z @ obs["slopes"][lang].astype(float) + obs["bias"][lang]

    def close(x, y):
        np.testing.assert_allclose(x, y, atol=1e-4, rtol=1e-5, equal_nan=False)

    close(raw["fb"], early)
    sign = orientation[..., None]
    f, b = early[..., 0], early[..., 1]
    for arm, expected in enumerate(
        (base + sign * f - b, sign * f, sign * base, 0.5 * sign * (base + f)), start=3
    ):
        close(scores[:, arm], expected)
    # The simple update is identically zero when the relation is positive.
    equal(scores[:, 2][orientation == 1], scores[:, 0][orientation == 1])


def check(obs, plan, raw, policy, expected, truth):
    target, direction, damaged = _join(plan, truth)
    _scores(obs, raw, policy["scores"], direction, damaged)
    pred = policy["scores"] > 0
    equal(policy["pred"], pred)
    correct = pred == target
    hits = np.count_nonzero(correct, axis=(-3, -2, -1))
    both = np.count_nonzero(correct.all(axis=2), axis=(-2, -1))
    wrong = np.count_nonzero(~correct.any(axis=2), axis=(-2, -1))
    flipped = np.count_nonzero(pred[:, :, 0] != pred[:, :, 1], axis=(-2, -1))
    equal(flipped, both + wrong)
    equal(hits, 2 * both + 256 - flipped)
    equal(hits[:, 0], np.full(3, 256))
    equal(flipped[:, 0], np.zeros(3))
    for name, count in (("hits", hits), ("both", both), ("flipped", flipped)):
        equal(expected[name], count)
    ci = _bounds(correct)
    np.testing.assert_allclose(expected["ci"], ci, atol=1e-10, rtol=0)
    gates = {
        "useful": both[0, 1] >= 160
        and hits[0, 1] - hits[0, 0] >= 64
        and ci[0, 0, 0] > 0,
        "unique": all(
            hits[0, 1] - hits[0, j] >= 8 and ci[0, j, 0] > 0 for j in (3, 4, 5, 6)
        ),
        "preserved": _preserved(raw["general"]),
    }
    for name, value in gates.items():
        equal(expected[name], value)
    by_language = np.stack(
        [np.count_nonzero(correct[:, :, :, i::2], axis=(-3, -2, -1)) for i in range(2)],
        axis=-1,
    )
    changes = np.count_nonzero(pred != pred[0], axis=(-3, -2, -1))
    equal(changes[2], np.zeros(7))
    equal(by_language.sum(-1), hits)
    return {
        **{key: np.asarray(value) for key, value in gates.items()},
        "bothWrong": wrong,
        "changedFromClean": changes,
        "hitsByLanguage": by_language,
        "reproduced": np.asarray(True),
    }


def report():
    import rtm_repair_memodaytenantflip_data as data

    ids = range(9075, 9080)
    checked = check(*(data.read(n) for n in ids), data.labels())
    return {
        "run": 9080,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in ids],
        "layout": "Independent four-record joins, complementary actions, equality on restoration, direct comparators and bilingual paired intervals.",
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodaytenantflip_data as data

    data.io.save(data.file(9080, "verify"), *report())
