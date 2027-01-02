"""R7989. Bound frozen suppressions by grouping actual observable tool returns."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES


def _counts():
    # One latent rate pair governs both the audit history and the current
    # two records. Sum exact counts before revealing the observed return pair.
    count = np.zeros((2, 2, 169, 2), dtype=object)
    for e, f in _RATES:
        histories = np.array(
            [a * b for a in _audit(e, 20) for b in _audit(f, 20)], dtype=object
        )
        for h, r, t in np.ndindex(2, 2, 2):
            n = (20 - e if h == t else e) * (20 - f if r == t else f)
            count[h, r, :, t] += n * histories
    total = 2 * len(_RATES) * 20**26
    if count.sum() != total:
        raise ArithmeticError("Missing observation mass")
    return count.astype(float) / float(total)


def _groups(runs, order, bucket):
    # Use the strings returned by the actual functions as the dictionary key.
    # The smallest implementation index is the canonical ID for the class.
    classes = {}
    for h, r in np.ndindex(2, 2):
        observed = (runs[order, 1 + h], runs[1 - order, 1 + r])
        classes.setdefault(observed, []).append((h, r))
    for members in classes.values():
        canonical = min(2 * h + r for h, r in members)
        if any(bucket[h, r] != canonical for h, r in members):
            raise ValueError("Invalid equivalence class")
        yield members


def _aggregate(votes, chosen, mass):
    # axes reader, audit pair, candidate, true version
    reward = np.stack(((1 + votes) / 2, (1 - votes) / 2), -1)
    full = reward[:, :, 0]
    learned = reward[np.arange(3)[:, None], np.arange(169), chosen]
    change = learned - full
    return np.stack(
        (
            (full * mass).sum((1, 2)),
            (learned * mass).sum((1, 2)),
            (reward * mass[:, None, :]).sum(-1).max(-1).sum(1),
            (reward.max(2) * mass).sum((1, 2)),
            np.full(3, mass.max(-1).sum()),
            (np.maximum(change, 0) * mass).sum((1, 2)),
            (np.maximum(-change, 0) * mass).sum((1, 2)),
            ((change != 0) * mass).sum((1, 2)),
        ),
        -1,
    )


def _table(d, x, a):
    profile = np.array(
        [0 if i >= j + 2 else 2 if j >= i + 2 else 1 for i, j in np.ndindex(13, 13)]
    )
    np.testing.assert_array_equal(x["profile"], profile)
    np.testing.assert_array_equal(x["rates"], np.asarray(_RATES) / 20)
    if (
        d["runs"].shape != (64, 3, 3)
        or a["bucket"].shape != (64, 2, 2, 2)
        or a["bucket"].dtype.kind not in "iu"
    ):
        raise ValueError("Expected observation pairs and bucket IDs")
    v = x["vote"]
    if v.shape != (2, 3, 64, 2, 2, 2, 17) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Invalid signed vote")
    internal = np.take(v, (0, 14, 15), axis=-1)
    direct = np.take(v, (8, 11, 12), axis=-1)
    np.testing.assert_array_equal(direct[0], direct[1])
    candidates = np.concatenate((internal, direct[:1]), 0).astype(float)
    if x["actions"].shape != (3, 169, 64, 2, 2, 2, 3):
        raise ValueError("Incorrect action layout")
    actions = x["actions"][..., 0]
    if actions.dtype.kind not in "iu" or not np.isin(actions, (0, 1, 2)).all():
        raise ValueError("Invalid learned action")
    mass = _counts()
    table = np.zeros((3, 16, 8))
    for tool, order in np.ndindex(64, 2):
        for group in _groups(d["runs"][tool], order, a["bucket"][tool, order]):
            h, r = group[0]
            votes = candidates[:, :, tool, order, h, r]
            choice = actions[:, :, tool, order, h, r]
            for u, w in group[1:]:
                np.testing.assert_array_equal(
                    votes, candidates[:, :, tool, order, u, w]
                )
                np.testing.assert_array_equal(choice, actions[:, :, tool, order, u, w])
            pooled = sum(mass[u, w] for u, w in group)
            table[:, tool // 4] += _aggregate(votes[:, profile], choice, pooled) / 8
    return table


def verify(d, x, b, a, y):
    table = _table(d, x, a)
    summary = table.mean(1)
    fixed = b["summary"][:, 0]
    np.testing.assert_allclose(summary[:2, :2], fixed[:, [1, 0]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(summary[2, :2], fixed[0, [12, 13]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fixed[0, 12:], fixed[1, 12:], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        table[..., 1] - table[..., 0], table[..., 5] - table[..., 6], rtol=0, atol=1e-12
    )
    target = np.column_stack((fixed[:, 1] + 0.005, fixed[:, 7:].max(1) + 0.02))
    possible = summary[:2, 2, None] + 1e-12 >= target
    result = {"table": table, "summary": summary, "possible": possible}
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memogatebound_policy as p

    sources = (7981, 7984, 7985, 7987, 7988)
    paths = (
        p.src.DEST,
        p.src.file(7984, "policy"),
        p.src.file(7985, "score"),
        p.DEST,
        p.file(7988, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7989,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Pool histories by actual returned value pairs within tool, order and audit history. Integrate hidden rates before maximizing, then check field metrics and the two average feasibility limits.",
    }
    if save:
        p.io.save(p.file(7989, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
