"""R9074. Independent provenance-query and matched counterfactual replay audit."""

import numpy as np

equal = np.testing.assert_array_equal


def _priorities(selected, evidence):
    """Build report groups without consulting any verification responses."""
    if selected.shape != (4, 64, 4) or not np.isin(selected, np.arange(-1, 128)).all():
        raise ValueError("Invalid case identifier")
    equal(evidence["ids"], selected)
    dice = evidence["features"][..., 0]
    risk = evidence["risk"]
    for x in (dice, risk):
        if x.shape != selected.shape or not np.all(
            (x[selected >= 0] >= 0) & (x[selected >= 0] <= 1)
        ):
            raise ValueError("Expected bounded features for selected cases")
    random = np.random.default_rng(907001).random((3, 64, 128))
    ties = random[[0, 1, 2, 0]]
    equal(evidence["tie"], ties)
    ranked = np.full((4, 5, 16, 2), -1, dtype=int)
    for phase, cases in enumerate(selected):
        work = []
        for i, ids in enumerate(cases):
            for candidate in np.unique(ids[ids >= 0]):
                group = np.flatnonzero(ids == candidate)
                priorities = (
                    risk[phase, i, group].sum(),
                    (1 - dice[phase, i, group]).sum(),
                    len(group),
                    0,
                )
                work.append((i, candidate, priorities, ties[phase, i, candidate]))
        # The fifth policy has no checks. A short list remains padded with -1.
        for kind in range(4):
            order = sorted(
                work, key=lambda row, k=kind: (-row[2][k], -row[3], row[0], row[1])
            )
            for rank, (q, a, _, _) in enumerate(order[:16]):
                ranked[phase, kind, rank] = (q, a)
    equal(ranked[0], ranked[3])
    return ranked


def _retractions(selected, policy):
    ranked = _priorities(selected, policy)
    queries = policy["queries"]
    equal(queries[..., :2], ranked)
    # Simulate the one-bit ledger answer from the episode's correct mapping.
    q, a = ranked.transpose(3, 0, 1, 2)
    equal(queries[..., 2], np.where(q < 0, -1, q == a))
    blocked = np.zeros((4, 5, 64, 4), dtype=bool)
    for p, kind, rank in zip(*np.nonzero((q != a) & (q >= 0)), strict=True):
        i = q[p, kind, rank]
        withheld = a[p, kind, rank]
        blocked[p, kind, i] |= selected[p, i] == withheld
    equal(policy["blocked"], blocked)
    equal(blocked[0], blocked[3])
    return blocked


def _bounds(correct, groups, seed, candidate):
    """Count hits per policy pair, then apply bootstrap multiplicities."""
    counts = []
    for a, b in groups:
        rows = [2 * a, 2 * a + 1, 2 * b, 2 * b + 1]
        counts.append(np.count_nonzero(correct[..., rows, :], axis=(-2, -1)))
    draws = np.random.default_rng(seed).integers(len(groups), size=(4096, len(groups)))
    weights = np.stack([np.bincount(v, minlength=len(groups)) for v in draws])
    sampled = np.stack(counts, axis=-1) @ weights.T
    delta = np.sort(sampled[..., candidate : candidate + 1, :] - sampled, axis=-1)
    ends = []
    for q in (1, 39):
        rank, rem = divmod(q * (len(draws) - 1), 40)
        ends.append(((40 - rem) * delta[..., rank] + rem * delta[..., rank + 1]) / 40)
    return np.stack(ends, axis=-1)


def check(plan, raw, base, policy, expected, target):
    selected = raw["chosen"][:, 0]
    blocked = _retractions(selected, policy)
    scores = base["scores"][:, :4]
    if scores.shape != (4, 4, 64, 4) or not np.isfinite(scores).all():
        raise ValueError("Invalid unverified readouts")
    equal(scores[:, :2], raw["scores"][:, :2])
    equal(scores[0], scores[3])
    # Apply a rejected relationship to all four readouts of each affected report.
    corrected = np.where(blocked[:, :, None], scores[:, None, :1], scores[:, None])
    equal(corrected[0], corrected[3])
    pred = corrected > 0
    equal(policy["pred"], pred)
    equal(pred[:, 4], base["pred"][:, :4])
    if target.shape != (64, 4) or not np.isin(target, [0, 1]).all():
        raise ValueError("Expected four binary labels per slot")
    groups = plan["groups"]
    if groups.shape != (16, 2):
        raise ValueError("Expected 16 paired clusters")
    equal(np.sort(groups.ravel()), np.arange(32))
    correct = pred == target
    hits = np.count_nonzero(correct, axis=(-2, -1))
    equal(expected["hits"], hits)
    ci = _bounds(correct[:, 0], groups, 907301, 1)
    np.testing.assert_allclose(expected["ci"], ci, atol=1e-10, rtol=0)
    # Count actual wrong uses removed, independently of answer changes.
    wrong = (selected >= 0) & (selected != np.arange(64)[:, None])
    remaining = np.count_nonzero(wrong[:, None] & ~blocked, axis=(-2, -1))
    prevented = remaining[:, 4:5] - remaining
    equal(prevented, np.count_nonzero(blocked, axis=(-2, -1)))
    equal(expected["prevented"], prevented)
    useful = (
        prevented[2, 0] >= prevented[2, 3] + 4
        and prevented[1, 0] >= prevented[1, 3] - 2
    )
    strong = useful and prevented[2, 0] >= max(prevented[2, 1:3]) + 2
    unique = all(
        hits[p, 0, 1] >= hits[p, 0, k] + 4 and ci[p, k, 0] > 0
        for p in (0, 1, 2)
        for k in (0, 2, 3)
    )
    gates = {"useful": useful, "strong": strong, "unique": unique}
    for key, value in gates.items():
        equal(expected[key], value)
    return {
        **{k: np.asarray(v) for k, v in gates.items()},
        "reproduced": np.asarray(True),
        "counts": np.count_nonzero(policy["queries"][..., 0] >= 0, axis=-1),
        "prevented": prevented,
    }


def report():
    import rtm_repair_memodayanchorvote_data as anchor
    import rtm_repair_memodayproofbudget_data as data

    source = (9065, 9066, 9067)
    checked = check(
        *(anchor.read(n) for n in source),
        data.read(9072),
        data.read(9073),
        anchor.labels(),
    )
    return {
        "run": 9074,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (*source, 9072, 9073)],
        "layout": (
            "Reconstructed query order given fixed risk scores, one-bit ledger replies, "
            "group retractions and matched predictions. Counts are queries per phase "
            "and policy. Prevented counts are invalid reports withheld."
        ),
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodayproofbudget_data as data

    data.io.save(data.file(9074, "verify"), *report())
