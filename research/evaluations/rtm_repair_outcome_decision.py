"""R6811. Paired trajectory comparisons for delayed success feedback."""

import numpy as np
import rtm_repair_outcome_past as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6811, "decision")
SEED = 680606
REPS = 10_000
EPS = 1e-12
PERIODS = ("0:240", "240:480", "480:720", "0:720", "240:720")
COMPARISONS = ("constant", "past", "prompt", "uniform", "noInverse", "perRequest")
PRIMARY = ("C-constant", "C-prompt")
GUARD = ("A-constant", "B-constant", "D-prompt")
PRED = ("C-constant", "inverseGainC-minus-inverseGainD", "prompt-minus-pastB")


def contrasts(lead):
    """Preserve pairing when comparing the value of inversion across scenarios."""
    whole, later = PERIODS.index("0:720"), PERIODS.index("240:720")

    def gap(reader, scenario, period):
        return lead[
            ..., COMPARISONS.index(reader), src.SCENARIOS.index(scenario), period
        ]

    primary = np.stack((gap("constant", "C", later), gap("prompt", "C", later)), -1)
    guard = np.stack(
        (
            gap("constant", "A", whole),
            gap("constant", "B", whole),
            gap("prompt", "D", later),
        ),
        -1,
    )
    predictions = np.stack(
        (
            primary[..., 0],
            gap("noInverse", "C", later) - gap("noInverse", "D", later),
            gap("past", "B", whole) - gap("prompt", "B", whole),
        ),
        -1,
    )
    return primary, guard, predictions


def summarize(path):
    """Draw the same path IDs across all strategies, scenarios and damage states."""
    if (
        tuple(src.READERS) != ("adaptive", *COMPARISONS)
        or tuple(src.SCENARIOS) != ("A", "B", "C", "D")
        or path.shape != (2, 2, 7, 4, 2, 2, 16, 3)
        or path.dtype.kind != "f"
        or not np.isfinite(path).all()
        or path.min() < 0
        or path.max() > 1
    ):
        raise ValueError("Incomplete success feedback paths or unexpected readers")
    # Equal-duration periods and equal weight for strong and irregular damage.
    blocks = path.mean(4, dtype=np.float64)
    levels = np.concatenate(
        (
            blocks,
            blocks.mean(-1, keepdims=True),
            blocks[..., 1:].mean(-1, keepdims=True),
        ),
        axis=-1,
    )
    rate = levels.mean((4, 5))
    paired = levels[:, :, :1] - levels[:, :, 1:]
    lead = paired.mean((4, 5))
    primary, guard, effects = contrasts(lead)
    rng = np.random.default_rng(SEED)
    intervals = []
    for panel in paired:
        # One independent sample per population. The panel's two models
        # share outcomes, so their contrasts also share the same weights.
        weights = rng.multinomial(16, np.full(16, 1 / 16), size=(REPS, 2))
        flat = np.moveaxis(panel, -1, -3).reshape(-1, 32)
        draws = (weights.reshape(REPS, 32) @ flat.T / 32).reshape(
            REPS, 2, len(COMPARISONS), 4, len(PERIODS)
        )
        intervals.append(
            [np.quantile(x, [0.025, 0.975], axis=0) for x in (draws, *contrasts(draws))]
        )
    band, primary_band, guard_band, effect_band = (
        np.stack(values, axis=1) for values in zip(*intervals, strict=True)
    )
    return {
        "rate": rate,
        "lead": lead,
        "interval": band,
        "primary": primary,
        "primaryInterval": primary_band,
        "guard": guard,
        "guardInterval": guard_band,
        "predictionEffect": effects,
        "predictionInterval": effect_band,
    }


def decide(primary, primary_interval, guard, effects):
    if (
        primary.shape != (2, 2, 2)
        or primary_interval.shape != (2, 2, 2, 2)
        or guard.shape != (2, 2, 3)
        or effects.shape != guard.shape
        or any(
            not np.isfinite(z).all() or np.abs(z).max() > 1 + EPS
            for z in (primary, primary_interval, guard)
        )
        or not np.isfinite(effects).all()
        or (primary_interval[0] > primary_interval[1]).any()
    ):
        raise ValueError("Invalid paired contrasts")
    gain = primary >= np.array([0.005, 0.01]) - EPS
    positive = primary_interval[0] > 0
    protect = guard >= -0.005 - EPS
    passed = (gain & positive).all(-1) & protect.all(-1)
    return {
        "gain": gain,
        "positive": positive,
        "protect": protect,
        "modelPass": passed,
        "screen": np.asarray(passed.all()),
        "predictions": effects > EPS,
    }


def report():
    # R6810 is emitted only after correction has been verified on all paths.
    io.load(src.file(6810, "verify"), PINS[6810])
    score = io.load(src.file(6809, "score"), PINS[6809])
    out = summarize(score["path"])
    out.update(
        decide(
            out["primary"],
            out["primaryInterval"],
            out["guard"],
            out["predictionEffect"],
        )
    )
    return {
        "run": 6811,
        "registration": REG,
        "sources": [PINS[n] for n in (6808, 6809, 6810)],
        "freeze": PINS[6808],
        "seed": SEED,
        "replicates": REPS,
        "readers": src.READERS,
        "scenarios": src.SCENARIOS,
        "periods": PERIODS,
        "comparisons": COMPARISONS,
        "primary": PRIMARY,
        "guard": GUARD,
        "predictions": PRED,
        "layout": (
            "Rate by panel, model, reader, scenario and period. Lead is adaptive minus "
            "each comparator with equal damage weights. Intervals prepend 95% lower "
            "and upper percentiles from paired resampling of 16 paths per population. "
            "Primary C gains over constant and prompt in 240:720 must be >= 0.005 and "
            "0.01 with positive lower bounds. Guard compares A and B to constant over "
            "0:720 and D to prompt over 240:720, each >= -0.005. All panel-model pairs "
            "must pass after R6810 restoration checks. Positive prediction effects favor "
            "adaptive over constant in C, a larger inversion gain in C than in D, both "
            "over 240:720, and prompt over past in B over 0:720. Direct simulation only."
        ),
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
