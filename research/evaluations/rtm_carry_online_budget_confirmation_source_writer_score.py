"""R5657. Pair retrained recurrent writers with the frozen R5654 comparisons."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_adjusted as adjusted


def evaluate(
    laws,
    pairs,
    params,
    actual,
    cost,
    recent,
    old_candidates,
    new_predictions,
    prior,
    baseline,
):
    """Return the report and arrays for one backbone, with positive gains favoring new.

    Replace only hidden, preMLP, direct and off. The reset serving as recent,
    three calculation controls and the marginal forecast all remain fixed.
    """
    recent, old_candidates, new_predictions, prior, baseline = (
        np.asarray(x, dtype=np.float64)
        for x in (recent, old_candidates, new_predictions, prior, baseline)
    )
    if (
        np.shape(laws) != (3, 4, 4, 2673, 3, 2)
        or np.shape(pairs) != (3, 4, 4, 64, 128, 2)
        or np.shape(params) != (3, 3, 4, 4, 64, 3)
        or np.shape(actual) != (4, 2)
        or recent.shape != (3, 2673)
        or old_candidates.shape != (3, 7, 2673)
        or new_predictions.shape != (3, 6, 2673, 4)
        or prior.shape != (3, 3, 4, 4, 64, 3)
        or baseline.shape != (3, 3, 4, 4, 64, 8, 3)
        or not np.isfinite(baseline).all()
        or not np.isfinite(prior).all()
    ):
        raise ValueError(
            "Expected matched R5654 inputs and six writer outputs per seed"
        )

    candidates = old_candidates.copy()
    candidates[:, :4] = new_predictions[:, :4, :, 0]
    scores, index, estimates = adjusted.evaluate(
        pairs, params, laws, actual, cost, recent, candidates
    )
    np.testing.assert_allclose(
        scores[..., 4:, :], baseline[..., 4:, :], rtol=0, atol=1e-12
    )
    doc, raw = adjusted.compare(scores, prior, baseline[..., :7, :])

    # Pair the same histories, families and response laws before summarizing.
    paired = (raw["vsOriginal"][..., 0, :] > 0).all(-1)
    old = baseline.mean((2, 3))[..., 0, :].mean(2)
    new = raw["mean"][..., 0, :].mean(2)
    delta = old[..., :2] - new[..., :2]
    improved = (delta > 0).all(-1)
    doc.update(
        strength=(index.mean((1, 2, 3, 4)) / 16).tolist(),
        zero=(index == 0).mean((1, 2, 3, 4)).tolist(),
        pairedCounts=paired.sum(2).tolist(),
        oldHidden=old.mean(1).tolist(),
        newHidden=new.mean(1).tolist(),
        seedDelta=delta.tolist(),
        seedImproved=improved.tolist(),
        improved=bool(improved.all()),
        controlError=float(np.abs(scores[..., 4:, :] - baseline[..., 4:, :]).max()),
    )
    raw.update(
        scores=scores,
        index=index,
        estimates=estimates,
        paired=paired,
        seedDelta=delta,
        seedImproved=improved,
    )
    return doc, raw
