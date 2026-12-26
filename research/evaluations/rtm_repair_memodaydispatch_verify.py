"""R9085. Independent audit of dispatch probes, propagation and paired inference."""

import numpy as np

equal = np.testing.assert_array_equal


def _bounds(values):
    """Paired score intervals over whole counterfactual world pairs."""
    rng = np.random.default_rng(908405)
    w = np.stack(
        [np.bincount(rng.choice(96, size=96), minlength=96) for _ in range(4096)]
    )
    samples = np.sort(values @ w.T, axis=-1) / 96
    out = []
    for q in (1, 39):
        i, r = divmod(q * (len(w) - 1), 40)
        out.append(((40 - r) * samples[..., i] + r * samples[..., i + 1]) / 40)
    return np.stack(out, axis=-1)


def _plan(history):
    """Recover Hamming distances independently and choose a farthest traversal."""
    packed = [
        int.from_bytes(x.tobytes(), byteorder="big")
        for x in np.packbits(history, axis=1)
    ]
    d = np.array([[(a ^ b).bit_count() for b in packed] for a in packed])
    remaining = set(range(64))
    first = min(remaining, key=lambda i: (d[i].sum(), i))
    selected = [first]
    remaining.remove(first)
    while len(selected) < 8:
        next_id = min(remaining, key=lambda i: (-min(d[i, j] for j in selected), i))
        selected.append(next_id)
        remaining.remove(next_id)
    return d, np.asarray(selected)


def _responses(past, current, chosen, d):
    """Recover each returned bit. A probe observes only the current source."""
    replies = current[..., chosen]
    decision = np.broadcast_to(past, (4, 2, 4, 64)).copy()
    confidence = np.ones_like(decision, dtype=int)
    for method, probe in enumerate((0, 0, 1)):
        tested = chosen[probe]
        for i in range(64):
            direct = i in tested
            if not direct and method == 1:
                continue
            # Force a probe to use its own label even if another history is identical.
            rank = (
                list(tested).index(i)
                if direct
                else min(range(8), key=lambda k: d[i, tested[k]])
            )
            j = tested[rank]
            switch = replies[..., probe, rank] != past[j]
            decision[..., method, i] = np.where(switch, 1 - past[i], past[i])
            confidence[..., method, i] = 0 if direct else (2 if d[i, j] <= 7 else 1)
    return replies, decision, confidence


def _predictions(panel, erased, current, choice, confidence):
    """A flat lookup keeps the model, intervention and confidence axes separate."""
    pick = []
    table = panel.reshape(2, 3, 384, 4)
    for path, method in ((0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (2, 0)):
        index = (
            128 * confidence[..., method, :]
            + 64 * choice[..., method, :]
            + np.arange(64)
        )
        pick.append(np.take(table[:, path], index, axis=1))
    pick.append(np.broadcast_to(erased[:, None, None], pick[0].shape))
    pick.append(np.take(table[:, 1], 64 * current + np.arange(64), axis=1))
    return np.stack(pick, axis=3).transpose(1, 2, 0, 3, 4, 5)


def _binary(x, shape):
    if x.shape != shape or x.dtype.kind not in "bui" or not np.isin(x, [0, 1]).all():
        raise ValueError(f"Expected binary array with shape {shape}")


def _world(obs, i):
    """Recover the simulator's four current grouping rules from the seeded past."""
    rng = np.random.default_rng(9081000 + i)
    slot = rng.permutation(64)
    past_group = slot // 8
    shared = rng.integers(2, size=192).reshape(8, 24)[past_group]
    error = rng.random(64 * 24).reshape(64, 24) < 0.10
    equal(obs["history"][i], np.abs(shared - error))
    prior = rng.integers(2, size=64)
    equal(obs["past"][i], prior)
    equal(obs["screen"][i], 1 - prior)
    groups = (past_group, slot // 4, rng.permutation(64) // 8, np.arange(64))
    equal(obs["groups"][i], np.stack(groups))
    for j, g in enumerate(groups):
        flip = rng.integers(2, size=len(set(g)))[g]
        equal(obs["source"][i, j, 0], np.where(flip, 1 - prior, prior))
    equal(obs["random"][i], rng.choice(64, 8, replace=False))


def check(obs, plan, policy, expected, truth):
    _binary(truth, (64, 4, 2))
    equal(np.sort(truth @ [2, 1], axis=-1), np.tile(np.arange(4), (64, 1)))
    _binary(obs["history"], (96, 64, 24))
    _binary(obs["source"], (96, 4, 2, 64))
    _binary(obs["past"], (96, 64))
    _binary(obs["panel"], (2, 3, 3, 2, 64, 4))
    _binary(obs["erased"], (2, 64, 4))
    _binary(policy["pred"], (96, 4, 2, 2, 8, 64, 4))
    equal(obs["source"][:, :, 0], 1 - obs["source"][:, :, 1])
    equal(plan["chosen"].shape, (96, 2, 8))
    masks = np.stack((truth[..., 0] != truth[..., 1], truth[..., 0] == truth[..., 1]))
    equal(masks.sum((1, 2)), [128, 128])
    counts = np.zeros((96, 4, 2, 2, 8, 2), dtype=np.int64)
    for world in range(96):
        _world(obs, world)
        d, order = _plan(obs["history"][world])
        equal(d, plan["distance"][world])
        chosen = np.stack((order, obs["random"][world]))
        if (
            chosen.dtype.kind not in "iu"
            or np.any((chosen < 0) | (chosen >= 64))
            or len(set(chosen[1])) != 8
        ):
            raise ValueError("Probe IDs must be distinct and in range")
        equal(plan["chosen"][world], chosen)
        current = obs["source"][world].astype(np.int64)
        reply, choice, confidence = _responses(obs["past"][world], current, chosen, d)
        for key, table in (
            ("replies", reply),
            ("choice", choice),
            ("confidence", confidence),
        ):
            equal(policy[key][world], table)
        pred = _predictions(obs["panel"], obs["erased"], current, choice, confidence)
        equal(policy["pred"][world], pred)
        target = np.where(current[..., None], truth[..., 1], truth[..., 0])
        correct = pred == target[:, :, None, None]
        for subset, mask in enumerate(masks):
            counts[world, ..., subset] = np.count_nonzero(correct[..., mask], axis=-1)
    # In each complementary pair, no-probe arms must split the 128 conflict outcomes.
    equal(counts.sum(axis=2)[:, :, :, [3, 6], 0], np.full((96, 4, 2, 2), 128))
    per_world = counts.sum(axis=2) / 2
    mean = per_world.sum(axis=0) / 96
    diff = per_world[:, :, :, :1] - per_world
    ci = _bounds(np.moveaxis(diff, 0, -1))
    equal(expected["counts"], counts)
    effect = diff.mean(0)
    source_hits = np.count_nonzero(
        policy["choice"] == obs["source"][..., None, :], axis=(0, 2, 4)
    )
    for key, result in (
        ("mean", mean),
        ("ci", ci),
        ("gain", effect),
        ("sourceAccuracy", source_hits / (96 * 2 * 64)),
    ):
        np.testing.assert_allclose(expected[key], result, atol=1e-10, rtol=0)

    def beats(arm, margin):
        return np.all((effect[0, :, arm, 0] >= margin) & (ci[0, :, arm, 0, 0] > 0))

    useful = beats(1, 8) and beats(2, 2) and np.all(effect[3, :, 1, 0] >= -2)
    unique = all(beats(k, 2) for k in (4, 5, 6))
    equal(expected["useful"], useful)
    equal(expected["unique"], unique)
    return {
        "useful": np.asarray(useful),
        "unique": np.asarray(unique),
        "reproduced": np.asarray(True),
        "effect": effect,
    }


def report():
    import rtm_repair_memodaydispatch_data as data

    ids = range(9081, 9085)
    checked = check(*(data.read(n) for n in ids), data.truth())
    return {
        "run": 9085,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in ids],
        "layout": "Independent Hamming traversal and replies. Paired effects by condition, model, comparator and conflict/control.",
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodaydispatch_data as data

    data.io.save(data.file(9085, "verify"), *report())
