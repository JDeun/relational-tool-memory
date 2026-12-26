"""R7678. Joint audit collection and prediction under a six-call paired budget."""

import numpy as np
import rtm_repair_memopartial_policy as p

io, PINS = p.io, p.PINS
LOCK = "c755aa539418605ed3d6ab049c02c3ef5e710fa0a55f768df9466f125edc327d"
COMMIT = "043006f1f95e054e420e1bacf5dd96e19528f9a2"
DEST = p.file(7678, "score")


def one_case(z, i, n, follow):
    # n=0 and n=2 occur only in all-agree and all-disagree cases respectively.
    l, r = divmod(i, 4)
    win = z["repeatCorrect"]
    mismatch = z["conflict"]
    out = np.zeros((*follow.shape, 4))
    if n == 2:
        if not mismatch[l] or not mismatch[r]:
            raise ValueError("Wasted double check")
        out[..., 0] = 1
    elif n == 0:
        if mismatch[l] or mismatch[r]:
            raise ValueError("Skipped unresolved conflicts")
        out[..., 2 * int(not win[l]) + int(not win[r])] = 1
    elif n == 1:
        for chosen in (0, 1):
            checked, other = (l, r) if chosen == 0 else (r, l)
            prob = z["checkLeft"][l, r] if chosen == 0 else 1 - z["checkLeft"][l, r]
            if not prob:
                continue
            if mismatch[other]:
                if not mismatch[checked]:
                    raise ValueError("Prioritize known disagreement")
                ok = follow if win[checked] == win[other] else 1 - follow
            else:
                ok = float(win[other])
            out[..., 0] += prob * ok
            out[..., 1 << chosen] += prob * (1 - ok)
    else:
        raise ValueError("Invalid budget")
    return out


def outcomes(z):
    follow = np.zeros((9, 3, 3, 6))
    follow[..., 0] = (z["history"] @ z["follow"])[:, :, None]
    follow[..., 1:3] = 0.5
    follow[..., 3] = 1
    follow[..., 5] = [1.0, 0.5, 0.0]
    residual = np.zeros((*follow.shape, 4))
    cost = np.zeros((3, 3, 6))
    skipped = np.zeros((3, 2))
    # Average both cases explicitly. Evidence from the current batch enters
    # the next history only, never the selection inside the current pair.
    for i, j in np.ndindex(16, 16):
        a, b = z["first"][i, j], z["first"][j, i]
        if a + b != 2:
            raise ValueError("Observation budget exceeded")
        w = z["batch"][:, i, j]
        for case, n in ((i, a), (j, b)):
            v = one_case(z, case, n, follow)
            if n != 1:
                base = one_case(z, case, 1, follow)
                if n == 0:
                    skipped[:, 0] += w * 0.5 * v[0, 0, :, 0, 0]
                    skipped[:, 1] += w * 0.5 * base[0, 0, :, 0, 0]
                v[..., 2, :] = base[..., 2, :]
            residual += v * w[None, None, :, None, None] * 0.5
            calls = np.full(6, n + 2, dtype=float)
            calls[2] = 3
            cost += w[None, :, None] * calls * 0.5
    np.testing.assert_allclose(cost, 3.0, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(residual.sum(-1), 1, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(
        residual[0, ..., 0, :], residual[0, ..., 1, :], rtol=0, atol=1.0e-12
    )
    np.testing.assert_allclose(
        residual[:, :, 1, 0], residual[:, :, 1, 1], rtol=0, atol=1.0e-12
    )
    np.testing.assert_allclose(residual[..., 2, 3], 0, atol=1.0e-12)
    if (residual[..., 0] > residual[..., 5:6, 0] + 1.0e-12).any():
        raise ValueError("Exceeded known-source reference")
    return residual, cost, skipped / (0.39**2 * 0.61**2)


def evaluate(x, z):
    res, calls, skipped = outcomes(z)
    vote = x["vote"]
    if vote.shape != (2, 64, 8, 4, 20) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid decisions")
    target = np.array(
        [
            [1 - 2 * (l ^ r ^ x1 ^ x2) for x1, x2 in np.ndindex(2, 2)]
            for _, l, r in np.ndindex(2, 2, 2)
        ]
    )
    response = np.zeros((3, 3, 6, 2, 20))
    for e in range(4):
        read = vote[:, :, :, np.arange(4) ^ e, :]
        score = ((1 + read * target[None, None, :, :, None]) / 2).mean((1, 2, 3))
        response += res[-1, ..., e, None, None] * score
    restore = res[-1, ..., 0]
    parity = restore + res[-1, ..., 3]
    i = np.arange(3)
    learning = res[..., 0][:, i, i, :]
    total = learning[-1].mean(0)
    metric = response[i, i].mean(0)
    gain = metric[0] - metric[2]
    learned = metric[0] - metric[1]
    passed = (
        total[0] - total[2] >= 0.01 - 1.0e-12
        and total[0] - total[1] >= 0.001 - 1.0e-12
        and min(gain[:, 0]) >= 0.0025 - 1.0e-12
        and min(learned[:, 0]) > 1.0e-12
        and min(gain[:, 14]) >= -1.0e-12
    )
    return {
        "restore": restore,
        "parity": parity,
        "calls": calls,
        "response": response,
        "learning": learning,
        "cumulative": learning.cumsum(0) / np.arange(1, 10)[:, None, None],
        "total": total,
        "metric": metric,
        "gain": gain,
        "learned": learned,
        "skipped": skipped,
        "errors": res,
        "neutral": z["history"][:, :, 8],
        "passed": np.array(passed),
    }


def report():
    if LOCK != PINS[7677]:
        raise ValueError("Changed audit allocation")
    return {
        "run": 7678,
        "registration": p.REG,
        "sources": [PINS[7674], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Past concordance, current concordance, decision rule, backbone and reading. Learning and cumulative indexed by number of completed batches. Skipped reports the all-agree case paired with a double conflict, paired check versus fixed.",
    }, evaluate(io.load(p.src.file(7674, "policy"), PINS[7674]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
