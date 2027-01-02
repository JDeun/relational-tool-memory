"""R9060. Rebuild retrieval, bilingual pair intervals and preregistered decisions."""

import numpy as np

WIDTHS = (4, 8, 16, 32)
equal = np.testing.assert_array_equal


def _layout(plan):
    groups = plan["groups"]
    if groups.shape != (16, 2) or groups.dtype.kind not in "iu":
        raise ValueError("Expected 16 paired policy IDs")
    rng = np.random.default_rng(905502)
    order = np.arange(32)
    rng.shuffle(order[:16])
    rng.shuffle(order[16:])
    equal(order, groups.ravel())
    # Swap both translations of the first policy pair in each quartet.
    address = np.tile(np.arange(64), (3, 1))
    for a, b in groups[::2]:
        for lang in (0, 1):
            i, j = 2 * a + lang, 2 * b + lang
            address[1, [i, j]] = [j, i]
    equal(plan["address"], address)
    pools = np.full((4, 64, 32), -1, dtype=int)
    for h, width in enumerate(WIDTHS):
        for block in order.reshape(-1, width):
            for lang in (0, 1):
                ids = np.sort(2 * block + lang)
                pools[h, ids, :width] = ids
    equal(plan["pools"], pools)
    return address, pools


def _routes(origin, raw, address, pools):
    """Rank candidates by scalar cosine with physical ID as the tie breaker."""
    vec = raw["pairs"].mean(1, dtype=float) - origin[np.arange(64) % 2]
    states = raw["states"].astype(float) - origin[np.arange(64) % 2, None]
    refs = raw["refs"]
    valid = refs[:, 0] > refs[:, 1]
    norm = np.maximum(np.linalg.norm(vec, axis=1), 1e-12)
    initial = np.full((3, 64, 4), -1, dtype=int)
    chosen = np.full((3, 4, 64, 4), -1, dtype=int)
    top = np.full((4, 64, 4), -1, dtype=int)
    for i, j in np.ndindex(64, 4):
        x = states[i, j]
        sim = (vec @ x) / (norm * max(np.linalg.norm(x), 1e-12))
        for h, size in enumerate(WIDTHS):
            ids = pools[h, i, :size]
            best = max((a for a in ids if valid[a]), key=sim.__getitem__, default=-1)
            top[h, i, j] = best
            for phase, a in enumerate(address[:, i]):
                if valid[a] and sim[a] >= 0.15:
                    initial[phase, i, j] = chosen[phase, h, i, j] = a
                elif best >= 0 and sim[best] >= max(0.15, sim[a] + 0.10):
                    chosen[phase, h, i, j] = best
    return initial, chosen, top


def _check_scores(scores, obs, raw, address, initial, chosen, top):
    if scores.shape != (3, 4, 9, 64, 4) or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for all states, widths and arms")
    equal(scores[0], scores[2])
    base = scores[:, :, 0]
    equal(base, np.broadcast_to(raw["direct"], base.shape))
    equal(raw["scores"][:, 0], base[:, 0])
    equal(raw["checks"], [[8, 0], [np.count_nonzero(chosen[1, -1, :2] >= 0), 0]])
    for arm, branch in ((6, 1), (4, 2)):
        equal(
            scores[:, :, arm],
            np.broadcast_to(raw["scores"][:, branch, None], base.shape),
        )
    equal(scores[:, :, 1], raw["scores"][:, 3:])
    lang = np.arange(64) % 2
    slope = obs["coef"].astype(float) / obs["scale"]
    center = raw["pairs"].mean(1, dtype=float) - obs["origin"][lang]
    offsets = np.append(-0.5 * (center * slope[lang]).sum(axis=1), 0.0)
    np.testing.assert_allclose(
        scores[:, :, 3], base + offsets[chosen], rtol=1e-5, atol=2e-5
    )
    # A sentinel appended at the end makes a missing case (-1) a no-op.
    corrections = np.append(-0.5 * raw["refs"].mean(1, dtype=float), 0.0)
    for arm, slots in (
        (2, chosen),
        (5, initial[:, None]),
        (7, address[:, None, :, None]),
        (8, top[None]),
    ):
        np.testing.assert_allclose(
            scores[:, :, arm], base + corrections[slots], rtol=1e-5, atol=2e-5
        )
    gated = np.where(initial[:, None] >= 0, scores[:, :, 6], base)
    equal(scores[:, :, 4], gated)
    # Where retry did not choose an extra case it must reproduce gated writes.
    same = chosen == initial[:, None]
    equal(scores[:, :, 1][same], gated[same])


def _intervals(correct, groups):
    """Weight complete policy pairs by resample counts and interpolate ranks."""
    counts = []
    for a, b in groups:
        ids = [2 * a, 2 * a + 1, 2 * b, 2 * b + 1]
        counts.append(np.count_nonzero(correct[..., ids, :], axis=(-2, -1)))
    draw = np.random.default_rng(905905).integers(16, size=(4096, 16))
    weights = np.stack([np.bincount(v, minlength=16) for v in draw])
    hits = np.stack(counts, axis=-1) @ weights.T
    diff = np.sort(hits[:, :, 1:2] - hits, axis=-1)
    ends = []
    for q in (1, 39):
        rank, fraction = divmod(q * (len(draw) - 1), 40)
        ends.append(
            ((40 - fraction) * diff[..., rank] + fraction * diff[..., rank + 1]) / 40
        )
    return np.stack(ends, axis=-1)


def check(obs, plan, raw, policy, expected, target):
    address, pools = _layout(plan)
    initial, chosen, top = _routes(obs["origin"], raw, address, pools)
    for record in (raw, policy):
        equal(record["initial"], initial)
        equal(record["chosen"], chosen)
    _check_scores(policy["scores"], obs, raw, address, initial, chosen, top)
    equal(policy["pred"], policy["scores"] > 0)
    rng = np.random.default_rng(905501)
    equal(target, np.stack([rng.permutation(4) for _ in range(64)]) % 2 == 0)
    correct = policy["pred"] == target
    hits = np.count_nonzero(correct, axis=(-2, -1))
    ci = _intervals(correct, plan["groups"])
    equal(expected["hits"], hits)
    equal(expected["ci"], ci)
    # Only the 128 displaced reports count toward address recovery.
    i, j = np.nonzero((address[1] != address[0])[:, None] & (initial[1] < 0))
    recovered = chosen[1, -1, i, j]
    good = np.count_nonzero(recovered == i)
    bad = np.count_nonzero((recovered >= 0) & (recovered != i))
    clean = hits[0, -1]
    retrieval = good >= 32 and bad <= 8 and clean[1] >= clean[4] - 4

    def wins(phase, arm):
        return (
            hits[phase, -1, 1] - hits[phase, -1, arm] >= 4 and ci[phase, -1, arm, 0] > 0
        )

    improved = wins(1, 4)
    unique = all(wins(p, arm) for p in (0, 1) for arm in (0, 2, 3, 5, 7, 8))
    probes = raw["general"]
    if (
        probes.shape != (24, 4)
        or not np.isfinite(probes).all()
        or np.any(probes[:, 1] < 0)
    ):
        raise ValueError("Invalid general question trace")
    equal(probes[:, 0], np.zeros(24))
    preserved = (
        probes[:, 1].mean() <= 0.02
        and np.count_nonzero(probes[:, 2] != probes[:, 3]) <= 1
    )
    equal(policy["preserved"], preserved)
    gates = {"retrieval": retrieval, "improved": improved, "unique": unique}
    for key, result in gates.items():
        equal(expected[key], result)
    return {
        **{k: np.asarray(v) for k, v in gates.items()},
        "preserved": np.asarray(preserved),
        "extraOnDisplaced": np.array([good, bad]),
        "reproduced": np.asarray(True),
    }


def report():
    import rtm_repair_memodayreroute_data as data

    ids = range(9055, 9060)
    checked = check(*(data.read(n) for n in ids), data.labels())
    return {
        "run": 9060,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in ids],
        "layout": (
            "Independent search and paired intervals conditional on fixed cases. "
            "Extra cases on displaced reports are correct then incorrect. "
            "Exact score restoration checked on all arms and widths."
        ),
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodayreroute_data as data

    data.io.save(data.file(9060, "verify"), *report())
