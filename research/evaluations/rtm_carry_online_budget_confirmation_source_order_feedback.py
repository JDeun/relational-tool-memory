"""R5716. Expected decision risk with paired, last-only and count-only evidence."""

import math

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_bound as bound

source, check = bound.source, bound.check
REG = bound.REG
LOCK = "651f4f7998cb28ff4bd6ce474d0f428fe13a5613f69ebeaa3f9d37db3d1488c1"
DEST = check.ROOT / "rtm-autoresearch-5716-confirmation-source-order_feedback.json"
RAW = DEST.with_suffix(".npz")
CONFIRMED = (0, 1, 2, 4, 8, 16)
RAW_COUNTS = (*CONFIRMED, 32, 64)
ARMS = ("paired", "last", "unpairedCounts", "oracle")
KEYS = (
    "run",
    "registration",
    "source",
    "arms",
    "schemes",
    "confirmed",
    "rawCounts",
    "price",
    "threshold",
)
EPS = bound.shifted.EPS


def binomial(n, p):
    return np.array([math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])


def prior(k, disagree):
    if not 0 <= disagree <= k:
        raise ValueError("Invalid count")
    return 0.0 if disagree else 1 / (1 + 2.0 ** (-k))


def recompute(log):
    if log.ndim != 2 or log.shape[1] != 2 or not np.isin(log, (0, 1)).all():
        raise ValueError("Expected paired binary confirmations")
    p = prior(len(log), np.count_nonzero(log[:, 0] != log[:, 1]))
    act, risk = bound.choose(p)
    return np.r_[p, act, risk, bound.posterior(p).ravel()]


def restore(limit):
    # Permuting completed records cannot change the paired rule. Cover every
    # count of mismatches with the corrected record either matching or not.
    errors = []
    for k in range(1, limit + 1):
        for rest in range(k):
            for first in (0, 1):
                x = np.zeros((k, 2), np.int8)
                x[0, 1] = first
                x[1 : 1 + rest, 1] = 1
                expected = recompute(x)
                wrong = x.copy()
                wrong[0, 1] = 1 - first
                corrupt = recompute(wrong)
                wrong[0] = x[0]
                fixed = recompute(wrong)
                errors.append(
                    [
                        k,
                        rest,
                        first,
                        float(abs(corrupt[0] - expected[0])),
                        float(abs(fixed - expected).max()),
                    ]
                )
    return np.array(errors)


def empirical():
    # Recover the two bit directions from the historical query, and which
    # target actually moved. Alternative query answers and latent flips are
    # not used to construct a completed record.
    c, y, w, law, _ = bound.read()
    observed = bound.shifted
    with np.load(observed.frozen.RAW) as f:
        replies = observed.evidence({k: f[k] for k in ("classes", "action", "reply")})[
            :, 0
        ]
    active = c[:, 0] != c[:, 5]
    moved = (y == c[:, 5:6]) & active[:, None]
    valid = moved.any(-1)
    if not np.all(moved[valid].sum(-1) == 1):
        raise ValueError("One outcome required")
    archived = np.stack(
        (
            1 - replies[valid],
            (moved.argmax(-1) != (c[:, 3:5] == c[:, :1]).argmax(-1))[valid],
        ),
        1,
    )
    weights = law[:, 2 * w[:, 6] + w[:, 7]] / observed.transfer.N
    np.testing.assert_allclose(weights @ valid, 1 / 3, atol=1e-10, rtol=0)
    np.testing.assert_allclose(weights @ active, 2 / 3, atol=1e-10, rtol=0)
    table = np.stack(
        [
            np.bincount(archived @ [2, 1], weights=v[valid], minlength=4) * 3
            for v in weights
        ]
    )
    np.testing.assert_allclose(
        table, [[0.25] * 4, [0.5, 0, 0, 0.5]], atol=1e-10, rtol=0
    )
    return archived, table


def paired(k):
    # Enumerate likelihoods of all mismatch counts for the independence and
    # coupling regimes. One discrepancy falsifies perfect coupling.
    likelihood = np.stack((binomial(k, 0.5), np.eye(1, k + 1)[0]))
    risks = np.zeros(2)
    for d, (a, b) in enumerate(likelihood.T):
        p = b / (a + b)
        if abs(p - prior(k, d)) > 1e-14:
            raise ArithmeticError("Posterior mismatch")
        risks += np.array([a, b]) * bound.choose(p)[1]
    return risks


def counts(k):
    # Preserve both margins even after deleting the correspondence. Equal
    # totals remain evidence for coupling, with likelihood ratio 1/P(total).
    h = binomial(k, 0.5)
    independent = np.outer(h, h)
    coupled = np.diag(h)
    np.testing.assert_allclose(coupled.sum(0), independent.sum(0))
    skip = bound.choose(0)[1]
    risk = skip * np.array([1 - h @ h, 0.0])
    for i, u in enumerate(h):
        a, b = independent[i, i], coupled[i, i]
        risk += np.array([a, b]) * bound.choose(b / (a + b))[1]
    return risk


def conditional(k):
    return np.stack((paired(k), paired(min(k, 1)), counts(k), bound.OPT))


def first(grid, risks):
    return [
        next(
            (
                n
                for n, row in zip(grid, risks, strict=True)
                if (row[i] - bound.OPT <= EPS + 1e-12).all()
            ),
            None,
        )
        for i in range(len(ARMS))
    ]


def report():
    source.prev.verify(bound.DEST, LOCK)
    archived, joint = empirical()
    limit = max(RAW_COUNTS)
    errors = restore(limit)
    if errors[:, 4].max() > 1e-10 or not (errors[:, 3] > 0).any():
        raise ArithmeticError("Correction")
    grid = np.stack([conditional(k) for k in range(limit + 1)])
    for k, row in enumerate(grid):
        p = prior(k, 0)
        expected = np.array([2.0 ** (-k) * (11 / 900 + p * p / 9), (1 - p) ** 2 / 9])
        np.testing.assert_allclose(row[0] - bound.OPT, expected, atol=1e-12, rtol=0)
        if (row < bound.OPT - 1e-12).any():
            raise ValueError("Better than informed rule")
    confirmed = grid[list(CONFIRMED)]
    freq = np.stack([np.pad(binomial(n, 1 / 3), (0, limit - n)) for n in RAW_COUNTS])
    complete = np.einsum("nk,kas->nas", freq, grid)
    np.testing.assert_allclose(freq.sum(-1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        freq @ np.arange(limit + 1), np.array(RAW_COUNTS) / 3, atol=1e-12, rtol=0
    )
    doc = {
        "run": 5716,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "schemes": bound.shifted.SCHEMES,
        "confirmed": CONFIRMED,
        "rawCounts": RAW_COUNTS,
        "price": bound.shifted.PRICE,
        "threshold": EPS,
        "firstConfirmed": first(CONFIRMED, confirmed),
        "firstRaw": first(RAW_COUNTS, complete),
        "correctionCases": len(errors),
        "correctionMax": float(errors[:, 4].max()),
        "changedByCorruption": int((errors[:, 3] > 0).sum()),
        "axes": {
            "records": "archived shared episodes by observed sentinel and target flips",
            "joint": "scheme by direction 00 01 10 11 conditional on shared",
            "riskConfirmed/riskRaw": "history size by arm by scheme. Current Brier plus current fee",
            "historyConfirmed/historyRaw": "expected previous episodes, confirmations, probes, fees, adjudicated target outputs",
            "restoration": "confirmed, mismatches in remaining records, original mismatch, delta after corruption, max after correction",
            "frequency": "raw grid by number of prior shared confirmations",
        },
    }

    def costs(n):
        v = np.array(n)
        return np.column_stack((v, v / 3, v * 2 / 3, 0.04 * v, 2 * v))

    return doc, {
        "records": archived,
        "joint": joint,
        "riskConfirmed": confirmed,
        "riskRaw": complete,
        "restoration": errors,
        "frequency": freq,
        "historyConfirmed": costs(3 * np.array(CONFIRMED)),
        "historyRaw": costs(RAW_COUNTS),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(*report(), DEST, KEYS)
