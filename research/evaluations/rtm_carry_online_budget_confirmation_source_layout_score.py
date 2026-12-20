"""R5644. Compare frozen forecasts on two layouts of the same 48 observations."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_probe_score as probe
import rtm_carry_online_budget_confirmation_source_split as split

LAWS = ("A", "B", "equal")
LAYOUTS = ("16_16_16", "32_8_8")
ARMS = ("hidden", "preMLP", "direct", "off", "cut", "reset")
FIELDS = probe.FIELDS
BASELINES = ("original", "ignore")
CONTROLS = ("off", "preMLP", "direct", "reset", "reference")
MARGIN = 0.0001


def _compare(scores, ignore, reference):
    """Compare losses within each seed and law before counting any successes."""
    recent = scores[:, :, 1, 0, :2]
    baselines = np.stack((scores[:, :, 0, 0, :2], ignore[..., :2]), axis=2)
    controls = np.stack(
        [scores[:, :, 1, ARMS.index(name), :2] for name in CONTROLS[:-1]]
        + [reference[..., :2]],
        axis=2,
    )
    gains = baselines - recent[:, :, None, :]
    advantages = controls - recent[:, :, None, :]
    passes = (gains >= MARGIN).all(-1)
    wins = (advantages > 0).all(-1)
    transfer = passes.all(-1)
    return {
        "gains": gains,
        "advantages": advantages,
        "passes": passes,
        "wins": wins,
        "transfer": transfer,
        "unique": transfer & wins.all(-1),
    }


def evaluate(truth, rows, rates, cost, original, recent, reference):
    """Return the JSON report and raw arrays for one backbone.

    Score both layouts on common histories. Use each seed's fitted rates for
    the action and update, and the true rates only to weight the two outcomes.
    The reference is R5641's six-path calculation under the same fitted rates.
    """
    truth, rates, cost, original, recent, reference = (
        np.asarray(v, dtype=np.float64)
        for v in (truth, rates, cost, original, recent, reference)
    )
    rows = np.asarray(rows)
    if (
        truth.shape != (2, 23409, 3, 2)
        or rows.shape != (23409, 4)
        or rates.shape != (4, 2)
        or cost.ndim != 0
        or reference.shape != (4, 3, 3, 3)
        or original.shape != (3, 6, 4913, 4)
        or recent.shape != (3, 6, 2673, 4)
        or not np.isfinite(reference).all()
        or any(
            not ((x[..., 0] >= 0) & (x[..., 0] <= 1)).all() for x in (original, recent)
        )
    ):
        raise ValueError(
            "Expected two laws, common grid, four rate pairs and matched prediction panels"
        )
    coarse = split.coarse(rows)
    if len(np.unique(np.ravel_multi_index(rows.T, split.SHAPE))) != len(rows):
        raise ValueError("Expected each history exactly once")
    a, b, c, d = rows.astype(np.intp, copy=False).T
    merged = ((a + b) * 9 + c) * 9 + d
    indices = ((original, coarse), (recent, merged))
    scores = np.empty((3, 3, 2, len(ARMS), len(FIELDS)))
    ignore = np.empty((3, 3, len(FIELDS)))
    prior = np.full(len(rows), 0.5)
    for seed, fitted in enumerate(rates[1:]):
        for law, joint in enumerate(truth):
            ignore[seed, law] = probe.evaluate(
                joint, prior, fitted, rates[0], cost, 1.0
            )
            for layout, (panel, idx) in enumerate(indices):
                for arm in range(len(ARMS)):
                    p = panel[seed, arm, idx, 0]
                    scores[seed, law, layout, arm] = probe.evaluate(
                        joint, p, fitted, rates[0], cost, 1.0
                    )
    for values in (scores, ignore):
        values[:, 2] = values[:, :2].mean(axis=1)
    fitted_ref = reference[1:, :, 2, :]
    raw = {"scores": scores, "ignore": ignore, "reference": fitted_ref}
    raw.update(_compare(scores, ignore, fitted_ref))
    doc = {
        "laws": LAWS,
        "layouts": LAYOUTS,
        "arms": ARMS,
        "fields": FIELDS,
        "baselines": BASELINES,
        "controls": CONTROLS,
        "referenceInfo": "R5641 fitted-rate direct calculation with all six paths supplied",
        "margin": MARGIN,
        "axes": {
            "scores": "seed law layout arm field",
            "ignore": "seed law field",
            "reference": "seed law field",
            "gains": "seed law baseline loss",
            "advantages": "seed law control loss",
            "passes": "seed law baseline",
            "wins": "seed law control",
            "transfer": "seed law",
            "unique": "seed law",
            "means": "same as raw after averaging seeds",
            "counts": "law",
        },
        "means": {
            key: raw[key].mean(0).tolist()
            for key in ("scores", "ignore", "reference", "gains", "advantages")
        },
        "flags": {
            key: raw[key].tolist() for key in ("passes", "wins", "transfer", "unique")
        },
    }
    for key in ("transfer", "unique"):
        doc[key + "Count"] = raw[key].sum(0).tolist()
        doc[key] = bool(raw[key][:, 2].all())
    return doc, raw
