"""R5801. Population comparison of fixed and uncertain change points, before sampling."""

import numpy as np
import rtm_regex_alert_ceiling as prev

task = prev.task
REG = "51685bcea759820b1f8c48a7f39906a4c29af240"
DEST = task.DEST.with_name("rtm-autoresearch-5801-regex-adaptive-ceiling.json")
ROBUST = tuple(
    (a, k, (0.5 if not k else 0.125) / 3)
    for a in (0.25, 1.0, 3.0)
    for k in (0, 2, 5, 7, 10)
)
HELD = tuple((a, k, 0.25 if not k else 0.125) for a in (0.18, 1.7) for k in (0, 3, 9))
MIXES = (prev.DEV, ROBUST, HELD)
NAMES = ("old", "mixed", "oracle")


def infer(h, mix=ROBUST):
    if h.ndim != 2 or h.shape[1] != 12 or not np.isin(h, [0, 1, 2]).all():
        raise ValueError("Expected twelve audits per history")
    paths = np.eye(3, dtype=np.int64)[h].cumsum(1)
    result = np.zeros((len(h), 3))
    for alpha, k, w in mix:
        a = paths[:, k - 1] if k else np.zeros_like(paths[:, 0])
        b = paths[:, -1] - a
        mass = prev.integrated(a, alpha) * prev.integrated(b, alpha)
        result += w * mass[:, None] * (b + alpha) / (12 - k + 3 * alpha)
    evidence = result.sum(1)
    return evidence, result / evidence[:, None]


def report():
    totals = []
    # Ordered histories are disjoint. No development, test or model sample is read.
    for start in range(0, 3**12, 3**9):
        history = np.stack(
            np.unravel_index(np.arange(start, start + 3**9), (3,) * 12), axis=1
        )
        forecasts = [infer(history, m) for m in MIXES]
        mass, p = forecasts[-1]
        truth = prev.risk(p, p)
        grid = []
        for i, (evidence, q) in enumerate(forecasts):
            if i == 0:
                np.testing.assert_allclose(q, task.prior(history), rtol=0, atol=1e-12)
            choice = task.choose(q)
            rows = np.arange(len(q))
            applied = prev.risk(p, q)
            baseline = applied[rows, choice]
            best = truth.min(1)
            choice_only = applied.min(1)
            forecast_only = truth[rows, choice]
            if (np.minimum(choice_only, forecast_only) < best - 1e-12).any():
                raise ArithmeticError("Infeasible counterfactual")
            grid.append(
                np.r_[
                    evidence.sum(),
                    evidence @ q,
                    mass
                    @ np.column_stack([baseline, choice_only, forecast_only, best]),
                    np.bincount(choice, weights=mass, minlength=3),
                ]
            )
        totals.append(grid)
    result = np.array(totals).sum(0)
    np.testing.assert_allclose(result[:, 0], 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result[:, 1:4], 1 / 3, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result[:, 8:].sum(1), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result[-1, 4:8], result[-1, 4], rtol=0, atol=1e-12)
    risk = result[:, 4:8]
    return (
        {
            "run": 5801,
            "registration": REG,
            "ordered": 3**12,
            "mixtures": MIXES,
            "names": NAMES,
            "risk": risk.tolist(),
            "improvement": float(risk[0, 0] - risk[1, 0]),
            "room": (risk[:, 0] - risk[:, 3]).tolist(),
            "choiceRoom": (risk[:, 0] - risk[:, 1]).tolist(),
            "axes": "totals=27 batches,rule,[mass,3 prior averages,actual risk,optimize choice only,optimize probabilities only,ideal,3 action proportions]",
        },
        {"totals": totals, "result": result},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    task.save(DEST, *report())
