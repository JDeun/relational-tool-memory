"""R9069. Independent bilingual retrieval, joint-score and recovery audit."""

from itertools import pairwise

import numpy as np

equal = np.testing.assert_array_equal


def _design(plan, target):
    rng = np.random.default_rng(906401)
    equal(target, np.stack([rng.permutation(4) for _ in range(64)]) % 2 == 0)
    order = np.arange(32)
    rng = np.random.default_rng(906402)
    rng.shuffle(order[:16])
    rng.shuffle(order[16:])
    groups = order.reshape(16, 2)
    equal(plan["groups"], groups)
    address = np.tile(np.arange(64), (4, 1))
    for a, b in groups[::2]:
        for lang in (0, 1):
            i, j = 2 * a + lang, 2 * b + lang
            address[1:3, i] = j
            address[1:3, j] = i
    equal(plan["address"], address)
    for phase, i in np.ndindex(4, 64):
        ids = np.arange(i % 2, 64, 2)
        if phase == 2 and address[phase, i] != i:
            ids[i // 2] += 64
        equal(plan["pools"][phase, i], ids)
    return address, groups


def _text(*parts):
    out = set()
    for text in parts:
        chars = [c for c in text.lower() if c.isalnum()]
        out.update(pairwise(chars))
    return out


def _similarity(x, vectors, origin):
    u = x - origin
    v = vectors - origin
    return (v @ u) / (
        max(np.linalg.norm(u), 1e-8) * np.maximum(np.linalg.norm(v, axis=1), 1e-8)
    )


def _select(scores, ids, valid):
    first, second = sorted(range(len(ids)), key=scores.__getitem__, reverse=True)[:2]
    if scores[first] < 0.20 or scores[first] - scores[second] < 0.10:
        return -1
    return ids[first] if valid[ids[first]] else -1


def _routes(obs, raw, address, centers, valid):
    """Rebuild each bank from its exchange status and rescan it in physical order."""
    text = [
        _text(q, *pair)
        for qkey, tkey in (("memory", "refs"), ("oldmemory", "oldtext"))
        for q, pair in zip(obs[qkey], obs[tkey], strict=True)
    ]
    chosen = np.full((4, 3, 64, 4), -1, dtype=int)
    for i, j in np.ndindex(64, 4):
        question = _text(obs["questions"][i], obs["reports"][i, j])
        x = raw["states"][i, j].astype(float)
        for phase in range(4):
            ids = np.arange(i % 2, 64, 2)
            assigned = address[phase, i]
            if phase == 2 and assigned != i:
                ids[i // 2] += 64
            dice = np.array(
                [
                    2 * len(text[a] & question) / max(1, len(text[a]) + len(question))
                    for a in ids
                ]
            )
            bonus = (ids == assigned) * 0.05
            bank = centers[ids]
            cos = _similarity(x, bank, bank.mean(axis=0))
            chosen[phase, 0, i, j] = _select(cos + 0.75 * dice + bonus, ids, valid)
            chosen[phase, 2, i, j] = _select(dice + bonus, ids, valid)
            sim = _similarity(x, bank, obs["origin"][i % 2])
            assigned_sim = sim[assigned // 2]
            if valid[assigned] and assigned_sim >= 0.15:
                chosen[phase, 1, i, j] = assigned
            elif valid[ids].any():
                rank = max(
                    (k for k, a in enumerate(ids) if valid[a]), key=sim.__getitem__
                )
                if sim[rank] >= max(0.15, assigned_sim + 0.10):
                    chosen[phase, 1, i, j] = ids[rank]
    equal(raw["chosen"], chosen)
    return chosen


def _scores(obs, raw, policy, address, centers, refs, chosen):
    s = policy["scores"]
    if s.shape != (4, 8, 64, 4) or not np.isfinite(s).all():
        raise ValueError("Expected finite scores in all four phases and eight arms")
    equal(s[0], s[3])
    equal(s[:, [0, 1, 4]], raw["scores"])
    equal(raw["checks"], [[np.count_nonzero(chosen[1, k, :2] >= 0), 0] for k in (0, 1)])
    equal(s[:, 0], np.broadcast_to(s[0, 0], (4, 64, 4)))
    # Skip and identical writes must lead to identical actual model readouts.
    for arm, route in ((1, 0), (4, 1)):
        skip = chosen[:, route] == -1
        equal(s[:, arm][skip], s[:, 0][skip])
    same = chosen[:, 0] == chosen[:, 1]
    equal(s[:, 1][same], s[:, 4][same])
    # The final element in each offset table gives zero correction for a skip.
    mean = np.append(-0.5 * refs.mean(axis=-1), 0.0)
    lang = np.arange(128) % 2
    delta = -0.5 * (centers - obs["origin"][lang])
    slope = obs["coef"].astype(float) / obs["scale"]
    proj = np.append(np.sum(delta * slope[lang], axis=-1), 0.0)
    for arm, table, selected in (
        (2, mean, chosen[:, 0]),
        (3, proj, chosen[:, 0]),
        (5, mean, chosen[:, 1]),
        (6, mean, chosen[:, 2]),
        (7, mean, address[:, :, None]),
    ):
        np.testing.assert_allclose(
            s[:, arm], s[:, 0] + table[selected], rtol=1e-5, atol=2e-5
        )
    equal(policy["pred"], s > 0)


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


def check(obs, plan, raw, policy, expected, target):
    address, groups = _design(plan, target)
    centers = np.concatenate((raw["pairs"], obs["oldpairs"])).mean(axis=1, dtype=float)
    refs = np.concatenate((raw["refs"], obs["oldrefs"])).astype(float)
    chosen = _routes(obs, raw, address, centers, refs[:, 0] > refs[:, 1])
    _scores(obs, raw, policy, address, centers, refs, chosen)
    correct = policy["pred"] == target
    hits = np.count_nonzero(correct, axis=(-2, -1))
    ci = _bounds(correct, groups, 906805, 1)
    equal(expected["hits"], hits)
    np.testing.assert_allclose(expected["ci"], ci, atol=1e-10, rtol=0)
    # Restrict both recovery and false-use counts to the designated 128 reports.
    damaged = np.flatnonzero(address[1] != np.arange(64))
    if len(damaged) != 32:
        raise ValueError("Expected half of the bilingual addresses to be displaced")
    counts = []
    for branch in (0, 1):
        displaced = chosen[1, branch, damaged]
        missing = chosen[2, branch, damaged]
        if np.any(missing == damaged[:, None]):
            raise ValueError("Unavailable case was reused")
        good = np.count_nonzero(displaced == damaged[:, None])
        wrong = np.count_nonzero(displaced >= 0) - good
        counts.append((good, wrong, np.count_nonzero(missing >= 0)))
    new, old = counts
    retrieval = (
        new[0] >= old[0] + 16
        and new[1] <= old[1] - 16
        and new[2] <= old[2] - 32
        and hits[0, 1] >= hits[0, 4] - 4
    )
    unique = all(
        hits[p, 1] >= hits[p, k] + 4 and ci[p, k, 0] > 0
        for p in range(3)
        for k in (0, 2, 3, 5, 6, 7)
    )
    probes = raw["general"]
    if (
        probes.shape != (24, 4)
        or not np.isfinite(probes).all()
        or np.any(probes[:, 1] < 0)
    ):
        raise ValueError("Invalid general probe data")
    equal(probes[:, 0], np.zeros(24))
    preserved = (
        probes[:, 1].mean() <= 0.02
        and np.count_nonzero(probes[:, 2] != probes[:, 3]) <= 1
    )
    gates = {
        "retrieval": retrieval,
        "absolute": new[2] <= 16,
        "preserved": preserved,
        "unique": unique,
    }
    for key, gate in gates.items():
        equal(expected[key], gate)
    return {
        **{k: np.asarray(v) for k, v in gates.items()},
        "reproduced": np.asarray(True),
        "displacedCounts": np.asarray(counts),
    }


def report():
    import rtm_repair_memodayanchorvote_data as data

    ids = range(9064, 9069)
    checked = check(*(data.read(n) for n in ids), data.labels())
    return {
        "run": 9069,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in ids],
        "layout": (
            "New then previous search. Counts cover correct and incorrect uses under "
            "displacement, followed by all uses under removal, on the same 128 reports. "
            "Exact four-phase restoration, general probes and paired intervals audited."
        ),
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodayanchorvote_data as data

    data.io.save(data.file(9069, "verify"), *report())
