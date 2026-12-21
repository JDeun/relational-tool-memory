"""R6804. Compare calibrated paired execution with its controls on new paths."""

import numpy as np
import rtm_repair_centered_data as src
import rtm_repair_centered_score as score
from rtm_repair_pivot_decision import DIRECT, EPS

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6804, "decision")
SEED = 679803
REPS = 10_000
COMPARISONS = (
    "off",
    "empty",
    "bestDirect",
    "prior",
    "flat",
    "calibrated",
    "paired",
    "episode",
    "relation",
    "bad",
    *DIRECT,
)
TARGET = np.array([0.03, 0.03, 0.01])


def differences(rate):
    """Select the highest direct score per draw, model, condition and group."""
    best = np.take(rate, [src.ARMS.index(k) for k in DIRECT], axis=-3).max(-3)
    control = np.stack(
        [
            best if k == "bestDirect" else rate[..., src.ARMS.index(k), :, :]
            for k in COMPARISONS
        ],
        axis=-1,
    )
    return rate[..., src.ARMS.index("internal"), :, :, None] - control


def summarize(path):
    if (
        path.shape != (2, 15, 2, 2, 16)
        or path.dtype.kind != "f"
        or not np.isfinite(path).all()
        or path.min() < 0
        or path.max() > 1
    ):
        raise ValueError("Expected both models and complete paired recovery paths")
    rate = path.mean(-1, dtype=np.float64)
    lead = differences(rate)
    rng = np.random.default_rng(SEED)
    # One multiplicity per path shared across actions, conditions and models.
    weights = rng.multinomial(16, np.full(16, 1 / 16), size=(REPS, 2))
    draws = np.einsum("bgp,macgp->bmacg", weights, path) / 16
    paired = differences(draws)
    return {
        "rate": rate,
        "lead": lead,
        "interval": np.quantile(paired, [0.025, 0.975], axis=0),
        "meanLead": lead.mean((1, 2)),
        "meanInterval": np.quantile(paired.mean((2, 3)), [0.025, 0.975], axis=0),
    }


def decide(lead, sign):
    if (
        lead.shape != (2, 2, 2, len(COMPARISONS))
        or not np.isfinite(lead).all()
        or sign.shape != (2, 15, *score.SHAPE)
        or not np.isin(sign, (-1, 0, 1)).all()
    ):
        raise ValueError("Missing comparisons or actions")
    internal = sign[:, src.ARMS.index("internal")]
    conditional = sign[:, src.ARMS.index("conditional")]
    count = (internal != conditional).sum(axis=(1, 4))
    disagree = count / (48 * 16)
    fraction = disagree.mean((1, 2))
    cells = lead[..., :3] >= TARGET - EPS
    mean = lead.mean((1, 2))
    pooled = mean[:, 3:5] >= 0.005 - EPS
    model = cells.all((1, 2, 3)) & pooled.all(1)
    return {
        "conditionalCount": count,
        "disagreeConditional": disagree,
        "disagreement": fraction,
        "cellPass": cells,
        "pooledPass": pooled,
        "modelPass": model,
        "screen": np.asarray(model.all()),
        "predictions": np.array(
            [
                (mean[:, COMPARISONS.index("prior")] > EPS).any(),
                (~cells[..., 2].all((1, 2))).all(),
                (fraction <= 0.01 + EPS).all(),
            ]
        ),
    }


def report():
    graded = io.load(score.DEST, PINS[6803])
    out = summarize(graded["path"])
    np.testing.assert_allclose(out["rate"], graded["rate"], rtol=0, atol=EPS)
    out.update(decide(out["lead"], graded["sign"]))
    return {
        "run": 6804,
        "registration": REG,
        "sources": [PINS[n] for n in (6800, 6801, 6802, 6803)],
        "freeze": [PINS[6800], PINS[6801]],
        "models": src.MODELS,
        "arms": src.ARMS,
        "conditions": score.CONDITIONS,
        "comparisons": COMPARISONS,
        "seed": SEED,
        "replicates": REPS,
        "layout": (
            "Rate by model, arm, condition and population. Lead by model, condition, "
            "population and comparator is internal minus comparator. MeanLead pools "
            "all four cells equally. Intervals prepend lower and upper percentiles from "
            "paired resampling of 16 trajectories within each population. The best "
            "direct control is reselected per cell and draw. CellPass tests off, empty "
            "and bestDirect gains >= 0.03, 0.03 and 0.01. PooledPass tests prior and "
            "flat gains >= 0.005. Both models must pass. ConditionalCount counts sign "
            "mismatches including ties per cell among 768 decisions. DisagreeConditional "
            "gives cell fractions, disagreement their mean per model. Predictions test "
            "any mean improvement over prior, neither model clearing all direct tests "
            "and both mean disagreement rates <= 0.01. Intervals are descriptive."
        ),
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
