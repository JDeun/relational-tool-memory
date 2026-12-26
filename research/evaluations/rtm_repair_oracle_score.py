"""R6121. Best possible Brier and correctness using frozen posteriors."""

import numpy as np
import rtm_repair_oracle_data as data

PINS = data.PINS
io = data.io
DEST = data.data.file(6121, "oracle-score")
SETS = ((0, 1, 2, 3), (1, 3), (3, 4, 5, 6, 7))


def score(p, target, site):
    if p.ndim != 5 or p.shape[2] != 8 or ((p < 0) | (p > 1) | ~np.isfinite(p)).any():
        raise ValueError("Invalid probabilities")
    if not (site.sum(-1) == 1).all():
        raise ValueError("Expected one fixed inspection")
    labels = target[:, None, None]
    correct = (p >= 0.5) == labels
    brier = (p - labels) ** 2
    # Scores can be chosen independently across test items. For a binary
    # target, no point between the endpoints beats the closest endpoint.
    best = np.stack([brier[:, :, group].min(2) for group in SETS], 2)
    possible = np.stack([correct[:, :, group].any(2) for group in SETS], 2)
    before = possible.sum(-1)
    matched = (possible | site[:, :, None]).sum(-1)
    after = np.minimum(before + 1, p.shape[-1])
    return {
        "loss": brier,
        "minLoss": best,
        "canCorrect": possible,
        "before": before,
        "matched": matched,
        "after": after,
        "directFirst": correct[:, :, 4:].sum(-1),
        "jointFirst": correct[:, :, 0].sum(-1),
    }


def report():
    v = io.load(data.DEST, PINS[6120])
    return {
        "run": 6121,
        "registration": data.REG,
        "source": PINS[6120],
        "sets": SETS,
        "layout": "Cohort, model, oracle set, pair, and optionally case. Ex post lower loss and upper counts. After may pick any missed case, matched only uses the off-reader inspection.",
    }, score(v["prob"], v["target"], v["site"])


if __name__ == "__main__":
    io.save(DEST, *report())
