"""R5669. Evaluate every historical histogram and next-event check under new mixtures."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_cause_fit as old
import rtm_carry_online_budget_confirmation_source_cause_policy as policy

source, check, REG = old.source, old.check, old.REG
LOCK = "024ec4a0222f2c77175a307f9fe050ffbf69778bc3d20724651a225e6b810103"
DEST = check.ROOT / "rtm-autoresearch-5669-confirmation-source-cause_score.json"
RAW = DEST.with_suffix(".npz")
TEST_M = (0.08, 0.32, 0.5, 0.70)
TEST_TV = ((0.9, 0.04), (0.1, 0.04), (0.5, 0.67))
PRICES = (0.03, 0.16)
ARMS = (
    "learned",
    "full",
    "smoothed",
    "independent",
    "mismatch",
    "individual",
    "direct",
    "oracle",
)
FIELDS = (
    "before",
    "selectedWithCost",
    "skip",
    "audit",
    "sentinel",
    "wrongDirection",
    "absShift",
)
GATES = ("separates", "usesRelation", "unique")


def factorized(p):
    # Reshape index b*2+d, and preserve both marginals exactly.
    cells = p.reshape(-1, 2, 2)
    independent = cells.sum(2, keepdims=True) * cells.sum(1, keepdims=True)
    return independent.reshape(-1, 4)


def conditional(table, choice, truth, price):
    """Integrate the final event and noisy sentinel after choosing an action."""
    if (
        table.shape != (*choice.shape, 5)
        or choice.ndim != 2
        or truth.shape != (choice.shape[1],)
        or not np.isin(truth, [0, 1]).all()
        or not np.isin(choice, [0, 1, 2]).all()
    ):
        raise ValueError("Unmatched predictions and actions")
    result = []
    p = table[..., 0]
    for b, d in ((0, 0), (0, 1), (1, 0), (1, 1)):
        y = truth.astype(int) ^ b ^ d
        before = (p - y) ** 2
        audited = (table[..., 1 + b] - y) ** 2 + policy.AUDIT_COST
        q = np.where(y, 1 - policy.FLIP, policy.FLIP)
        probed = (
            (1 - q) * (table[..., 3] - y) ** 2 + q * (table[..., 4] - y) ** 2 + price
        )
        result.append(
            np.stack(
                (
                    before,
                    np.choose(choice, [before, audited, probed]),
                    choice == 0,
                    choice == 1,
                    choice == 2,
                    (p - 0.5) * (y - 0.5) < 0,
                    np.abs(p - 0.5),
                ),
                axis=-1,
            ).mean(1)
        )
    return np.stack(result, 1)


def integrate(cell, likelihood, worlds):
    return np.einsum("wh,wc,hcf->wf", likelihood, worlds, cell, optimize=True)


def oracle(direct, worlds, price):
    table, risk, choice = policy.choose(direct, worlds, price)
    cells = conditional(table, choice, direct[:, 0], price)
    result = (worlds[:, :, None] * cells).sum(1)
    np.testing.assert_allclose(result[:, 0], risk[:, :, 0].mean(1), rtol=0, atol=1e-12)
    np.testing.assert_allclose(result[:, 1], risk.min(2).mean(1), rtol=0, atol=1e-12)
    return result


def summarize(scores):
    if scores.shape != (3, 2, 12, 8, 7) or not np.isfinite(scores).all():
        raise ValueError("Expected 3 seeds, two prices, 12 worlds, eight methods")
    np.testing.assert_allclose(scores[..., 2:5].sum(-1), 1.0, rtol=0, atol=1e-12)
    if (scores[..., :7, :2] + 1e-12 < scores[..., 7:, :2]).any():
        raise ArithmeticError("Impossible gain below conditional risk floor")
    mean = scores.mean((1, 2))
    gain = mean[:, 1:, :2] - mean[:, :1, :2]
    separates = ((gain[:, [2, 3], 1] >= 0.001) & (gain[:, [2, 3], 0] >= -0.001)).all(1)
    relation = (gain[:, 4] >= 0.01).all(1)
    unique = (gain[:, [0, 1, 5]] >= 0.0001).all((1, 2))
    flags = np.stack((separates, relation, unique), axis=-1)
    report = {
        "mean": mean.tolist(),
        "gain": gain.tolist(),
        "flags": flags.tolist(),
        "byCause": scores.reshape(3, 2, 4, 3, 8, 7).mean((0, 1, 2)).tolist(),
        "byMismatch": scores.reshape(3, 2, 4, 3, 8, 7).mean((0, 1, 3)).tolist(),
        "byPrice": scores.mean((0, 2)).tolist(),
    }
    report.update({k: bool(flags[:, j].all()) for j, k in enumerate(GATES)})
    return report, flags


def report():
    source.prev.verify(old.DEST, LOCK)
    cases, u, direct = old.binding()
    with np.load(old.RAW) as f:
        for k, v in (
            ("seeds", old.SEEDS),
            ("cases", cases),
            ("u", u),
            ("direct", direct),
            ("fields", old.FIELDS),
        ):
            np.testing.assert_array_equal(f[k], v)
        counts = f["counts"]
        worlds = old.law.worlds(TEST_M, TEST_TV)
        if (worlds[:, None] == f["worlds"][None]).all(-1).any():
            raise ValueError("Reused world")
        lk = old.law.likelihood(counts, worlds)
        obs = old.summaries(counts, lk).reshape(4, 3, 17)
        dev = float(np.ptp(obs, axis=1).max())
        if dev > 1e-12:
            raise ValueError("Different mismatch evidence")
        learned, full, marginal = f["prediction"], f["full"], f["marginal"]
    smooth = (counts + 0.5) / 18.0
    independent = factorized(smooth)
    scores = np.empty((3, 2, 12, 8, 7))
    actions = np.empty((3, 2, 7, len(counts), 32), np.int8)
    for i, price in enumerate(PRICES):
        scores[:, i, :, 7] = oracle(direct, worlds, price)
        for j in range(3):
            hypotheses = (
                learned[j],
                full,
                smooth,
                independent,
                marginal,
                learned[j],
                full,
            )
            for a, h in enumerate(hypotheses):
                forecasts = direct if a == 6 else u[j, int(a == 5)]
                table, _, choice = policy.choose(forecasts, h, price)
                actions[j, i, a] = choice
                cell = conditional(table, choice, direct[:, 0], price)
                scores[j, i, :, a] = integrate(cell, lk, worlds)
    np.testing.assert_allclose(
        scores[:, 0, :, :, 0], scores[:, 1, :, :, 0], atol=1e-12, rtol=0
    )
    doc, flags = summarize(scores)
    doc.update(
        run=5669,
        registration=REG,
        source=LOCK,
        fields=FIELDS,
        arms=ARMS,
        gates=GATES,
        seeds=old.SEEDS,
        prices=PRICES,
        mismatch=TEST_M,
        tv=TEST_TV,
        error=dev,
        archiveCost=16 * policy.AUDIT_COST,
        axes={
            "scores": "seed price world arm field",
            "mean": "seed arm field",
            "gain": "seed control loss, control minus learned",
            "actions": "seed price firstSevenArms history case. 0 skip 1 audit 2 sentinel",
            "likelihood": "world history",
            "flags": "seed gate",
            "byCause": "tv arm field",
            "byMismatch": "mismatch arm field",
            "byPrice": "price arm field",
            "worlds": "world (00,01,10,11)",
        },
    )
    return doc, {
        "scores": scores,
        "worlds": worlds,
        "likelihood": lk,
        "actions": actions,
        "flags": flags,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "fields",
            "arms",
            "gates",
            "seeds",
            "prices",
            "mismatch",
            "tv",
        ),
    )
