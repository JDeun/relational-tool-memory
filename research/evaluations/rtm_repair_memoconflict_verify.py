"""R7511. Replay two-tool rechecking by enumerating truths and error flags."""

from itertools import product

import numpy as np
from rtm_repair_apimemo_verify import _check

_RATES = ((1, 7), (2, 5), (4, 4), (5, 2), (7, 1))


def decisions(d, x):
    """Use the two observed operator choices without knowledge of either truth."""
    paths = np.asarray(x["paths"])
    phi = np.asarray(d["testPhi"], dtype=float)
    if (
        paths.shape != (2, 32, 2, 2, 2, 2, 2, 16)
        or paths.dtype.kind != "i"
        or not np.isin(paths, (-1, 0, 1)).all()
        or phi.ndim != 4
        or phi.shape[:3] != (32, 3, 2)
        or not phi.shape[-1]
        or not np.isfinite(phi).all()
    ):
        raise ValueError("Unexpected path or coordinate table")
    votes = np.empty((3, 32, 8, 2, 2, 3), dtype=np.int8)
    similarity = np.empty((32, 2, 2))
    for i, a, b in np.ndindex(32, 2, 2):
        past, check, options = phi[i]
        similarity[i, a, b] = np.round(np.sum(past[a] * check[b]), 12)
        left = past[a] @ (options[0] - options[1])
        right = check[b] @ (options[0] - options[1])
        gaps = np.array([(left + right) / 2, left, right])
        votes[2, i, :, a, b] = np.where(abs(gaps) <= 1e-12, 0, np.sign(gaps))
        for j, (lang, alias, slip) in enumerate(np.ndindex(2, 2, 2)):
            row = paths[:, i, lang, alias, alias, slip]
            joint = row[:, a, 0 if a == b else 13]
            if not np.array_equal(joint, row[:, 1 - a, 14 if a == b else 10]):
                raise ValueError("Hidden truth changed an identical pair of records")
            votes[:2, i, j, a, b] = np.column_stack(
                (joint, row[:, a, 15], row[:, b, 11])
            )
    strength = np.abs(votes[..., 1] - votes[..., 2]).reshape(3, 32, 8, 4)
    pick = np.full((3, 16, 8, 4, 4, 5), 0.5)
    sim = similarity.reshape(32, 4)
    for i, a, b in np.ndindex(16, 4, 4):
        gap = strength[:, i, :, a] - strength[:, i + 16, :, b]
        left = 0.5 * (1 + np.sign(gap))
        row = pick[:, i, :, a, b]
        row[..., 0] = left
        row[..., 2] = 1 - left
        row[..., 3] = 0.5 * (1 + np.sign(sim[i + 16, b] - sim[i, a]))
        row[..., 4] = left[2]
    return {"votes": votes, "similarity": similarity, "pick": pick}


def _credit(vote, truth):
    return np.where(vote == 0, 1, 2 * (vote == 1 - 2 * truth))


def rebuild(z):
    """Both tools have independent rules, two noisy records and one shared audit."""
    v = z["votes"]
    twice = (2 * z["pick"]).astype(np.int64)
    totals = np.zeros((3, 3, 5, 7), dtype=np.int64)
    # Weights out of 20 for a correct rerun, an incorrect rerun, and a copy.
    rerun = np.array([[20, 0, 0], [18, 2, 0], [9, 1, 10]])
    for w, t, a, b, c, d in product((0, 1), repeat=6):
        lp, lc, rp, rc = w ^ a, w ^ b, t ^ c, t ^ d
        choose = twice[..., 2 * lp + lc, 2 * rp + rc, :]
        left = _credit(v[:, :16, :, lp, lc, 0], w)
        right = _credit(v[:, 16:, :, rp, rc, 0], t)
        check = _credit(v[:, :16, :, lp, lc, 2], w) + _credit(
            v[:, 16:, :, rp, rc, 2], t
        )
        # Keep the untreated side fixed in each possible replacement branch.
        cases = np.empty((3, 3, 7), dtype=np.int64)
        for k in range(3):
            new_l = left if k == 2 else _credit(v[:, :16, :, w ^ k, lc, 0], w)
            new_r = right if k == 2 else _credit(v[:, 16:, :, t ^ k, rc, 0], t)
            repaired = (
                choose * (new_l + right)[..., None]
                + (2 - choose) * (left + new_r)[..., None]
            )
            cases[:, k, :5] = repaired.sum((1, 2))
            cases[:, k, 5] = 2 * (left + right).sum((1, 2))
            cases[:, k, 6] = 2 * check.sum((1, 2))
        weighted = np.einsum("sk,rkm->rsm", rerun, cases)
        for j, (p, q) in enumerate(_RATES):
            mass = 1
            for bit, rate in zip((a, b, c, d), (p, q, p, q), strict=True):
                mass *= rate if bit else 20 - rate
            totals[:, :, j] += mass * weighted
    # Four truth pairs, five probabilities, tie split, 128 contexts and
    # two decisions per context worth two half-points each.
    expected = totals / (4 * 20**5 * 2 * 128 * 4)
    means = expected.mean(2)
    valid = np.empty(3, dtype=bool)
    for r, (perfect, noisy, copy) in enumerate(means):
        valid[r] = (
            perfect[0] - perfect[1] >= 0.01 - 1e-12
            and perfect[0] - perfect[3] > 1e-12
            and perfect[0] - perfect[4] > 1e-12
            and noisy[0] >= noisy[1] - 1e-12
            and copy[0] >= copy[1] - 1e-12
        )
    prediction = expected[:, 0, 4, 0] - expected[:, 0, 4, 1] >= 0.01 - 1e-12
    return {"expected": expected, "valid": valid, "prediction": prediction}


def verify(d, x, z, y):
    derived = decisions(d, x)
    _check({k: z[k] for k in derived}, derived)
    result = rebuild(derived)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memoconflict_policy as p

    io, pins = p.io, p.PINS
    d = io.load(p.src.DEST, pins[7503])
    x = io.load(p.src.file(7506, "policy"), pins[7506])
    z = io.load(p.file(7509, "policy"), pins[7509])
    y = io.load(p.file(7510, "score"), pins[7510])
    return {
        "run": 7511,
        "registration": p.REG,
        "sources": [pins[n] for n in (7503, 7506, 7509, 7510)],
        "layout": "Check rankings, then enumerate independent truths, four record flags and each recheck outcome with integer weights. Only the first two readers enter the joint decision. Cosine is a diagnostic control.",
    }, verify(d, x, z, y)


if __name__ == "__main__":
    import rtm_repair_memoconflict_policy as p

    p.io.save(p.file(7511, "verify"), *report())
