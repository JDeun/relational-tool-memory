"""R6796. Screen two-write pivot readers on matched development trajectories."""

import numpy as np
import rtm_repair_pivot_data as src
import rtm_repair_pivot_score as score

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6796, "decision")
SEED = 679101
REPS = 10_000
EPS = 1e-12
DIRECT = ("soft", "sharp", "hard", "conditional")
COMPARISONS = (
    "off",
    "empty",
    "bestDirect",
    "noFirst",
    "fixed",
    "episode",
    "relation",
    "bad",
    *DIRECT,
)
TARGET = np.array([0.03, 0.01, 0.01])


def differences(rate):
    """Require the best direct control in each cell, including in each draw."""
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
        path.shape != (2, 13, 2, 2, 16)
        or path.dtype.kind != "f"
        or not np.isfinite(path).all()
        or path.min() < 0
        or path.max() > 1
    ):
        raise ValueError("Expected two models and complete paired recovery paths")
    rate = path.mean(-1, dtype=np.float64)
    lead = differences(rate)
    # Independent samples within each population, preserving both backbones,
    # all conditions and all readers for every selected trajectory.
    rng = np.random.default_rng(SEED)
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


def decide(lead):
    if lead.shape != (2, 2, 2, len(COMPARISONS)) or not np.isfinite(lead).all():
        raise ValueError("Missing comparisons")
    cells = lead[..., :3] >= TARGET - EPS
    pooled = lead[..., 3:5].mean((1, 2)) >= 0.005 - EPS
    model = cells.all((1, 2, 3)) & pooled.all(1)
    # The two conditions here are strong and irregular, pooling populations.
    attention = lead[..., COMPARISONS.index("fixed")].mean(-1)
    damage = lead[..., COMPARISONS.index("bad")].mean((1, 2))
    return {
        "cellPass": cells,
        "pooledPass": pooled,
        "modelPass": model,
        "screen": np.asarray(model.all()),
        "predictions": np.array(
            [
                (attention > EPS).any(1).all(),
                (~cells[..., 2].all((1, 2))).all(),
                (damage >= 0.03 - EPS).any(),
            ]
        ),
    }


def report():
    graded = io.load(score.DEST, PINS[6795])
    out = summarize(graded["path"])
    np.testing.assert_allclose(out["rate"], graded["rate"], rtol=0, atol=EPS)
    out.update(decide(out["lead"]))
    return {
        "run": 6796,
        "registration": REG,
        "sources": [PINS[n] for n in (6792, 6793, 6794, 6795)],
        "freeze": [PINS[6792], PINS[6793]],
        "models": src.MODELS,
        "arms": src.ARMS,
        "conditions": score.CONDITIONS,
        "comparisons": COMPARISONS,
        "seed": SEED,
        "replicates": REPS,
        "layout": (
            "Rate by model, arm, condition and population. Lead by model, condition, "
            "population and comparison is internal minus comparator. MeanLead pools "
            "the four cells equally. Intervals prepend lower and upper percentiles, "
            "jointly resampling 16 trajectories per population and reselecting the "
            "best of four direct controls per cell on every draw. CellPass requires "
            "off, empty and bestDirect gains >= 0.03, 0.01 and 0.01. PooledPass "
            "requires noFirst and fixed mean gains >= 0.005. Both gates are needed "
            "per model. Intervals are descriptive. Predictions test a gain over "
            "fixed in some condition per model, both failing direct superiority "
            "and a mean drop >= 0.03 with damaged evidence in at least one model. "
            "Development only, using previously tested prompts and paths."
        ),
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
