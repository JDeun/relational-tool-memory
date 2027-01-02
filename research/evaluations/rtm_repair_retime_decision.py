"""R6700. Separate retention of a trust rule from evidence for internal writes."""

import numpy as np
import rtm_repair_retime_stream as src

io = src.io
PINS = src.PINS
DEST = src.file(6700, "decision")
SEED = 670001
REPS = 10000
METRICS = ("recovery", "loss", "accuracy", "priority")
READERS = ("off", "internal", "linear", "tanh", "tangent", "tangentFit", "empty")
EPS = 1e-12


def bootstrap(path):
    """Pair every world and reader comparison by population, parity and path."""
    if path.shape != (2, 4, 2, 32, 4) or not np.isfinite(path).all():
        raise ValueError("Invalid paired path differences")
    rng = np.random.default_rng(SEED)
    counts = np.empty((REPS, 2, 32))
    for parity in (0, 1):
        counts[:, :, parity::2] = rng.multinomial(
            16, np.full(16, 1 / 16), size=(REPS, 2)
        )
    # One trajectory, including all its wordings, seeds and scenarios, is one
    # resampling unit. Compute the dynamic contrast before taking quantiles.
    draws = np.einsum("bgp,mcgpk->bmck", counts, path) / 64
    scenario = path.mean((2, 3))
    return {
        "center": scenario[:, 1:, 0].mean(1),
        "interval": np.quantile(draws[:, :, 1:, 0].mean(2), [0.025, 0.975], axis=0),
        "scenario": scenario,
        "scenarioInterval": np.quantile(draws, [0.025, 0.975], axis=0),
    }


def decide(metric, correct, ordinary):
    """Only the history gate is primary. Preserve the always-on diagnostic."""
    if (
        metric.shape != (2, 2, 2, 2, 7, 4, 4, 2, 32, 4)
        or correct.shape != (2, 2, 2, 2)
        or ordinary.shape != (2, 4)
        or not np.isfinite(metric).all()
        or (metric < 0).any()
        or (metric > 1).any()
        or not np.isin(correct, np.arange(5)).all()
        or not np.isin(ordinary, np.arange(25)).all()
    ):
        raise ValueError("Invalid comparison panel")
    # Model, seed, gate, trust rule, reader, condition, population, metric.
    means = metric.mean((5, 8), dtype=np.float64)
    internal = metric[:, :, 0, :, 1].astype(float, copy=False)
    path = (internal[:, :, 1] - internal[:, :, 0]).mean((1, 2))
    paired = bootstrap(path)
    delta = means[:, :, :, 1, 1] - means[:, :, :, 0, 1]
    dynamic = delta[:, :, 0, 1:].mean(2)
    check = np.stack(
        [
            dynamic[..., 0] >= 0.001 - EPS,
            dynamic[..., 1] <= 0.001 + EPS,
            delta[:, :, 0, 0, :, 0] >= -0.001 - EPS,
        ],
        -1,
    )
    positive = paired["interval"][0] > 0
    keep = check.all((1, 2, 3)) & positive

    # Direct comparators may use either trust rule, but must stick to a
    # single rule and reader within a seed, condition and population.
    v = means[:, :, 0]
    candidate = v[:, :, 1, 1]
    direct = v[:, :, :, 2:6, ..., 0].max((2, 3))
    rivals = np.stack([v[:, :, 1, 0, ..., 0], direct, v[:, :, 1, 6, ..., 0]], -1)
    lead = candidate[..., 0, None] - rivals
    passed = np.concatenate(
        [
            lead >= np.array([0.03, 0.01, 0.01]) - EPS,
            candidate[..., 1, None] <= 0.01 + EPS,
        ],
        -1,
    )
    intent = (correct[:, 0] >= 3).all((1, 2))
    safe = ordinary[:, 0] == 0
    unique = passed[:, :, 1:].all((1, 2, 3, 4)) & intent & safe
    gain = paired["scenario"][:, 1:, 0].mean(0)
    return {
        "mean": means,
        "delta": delta,
        "path": path,
        **paired,
        "check": check,
        "positive": positive,
        "modelKeep": keep,
        "keep": np.asarray(keep.all()),
        "lead": lead,
        "pass": passed,
        "intentPass": intent,
        "generalPass": safe,
        "modelPass": unique,
        "screen": np.asarray(unique.all()),
        "predictions": np.array(
            [gain[1] > max(gain[0], gain[2]), not check[..., 0].all()]
        ),
    }


def report():
    freeze = PINS[6697]
    io.load(src.file(6699, "verify"), PINS[6699])
    score = io.load(src.file(6698, "score"), PINS[6698])
    gate = io.load(
        io.ROOT / "rtm-autoresearch-6678-prefix-repair-crossbody-score.json", PINS[6678]
    )
    result = decide(score["metric"], gate["correct"], gate["ordinary"])
    return {
        "run": 6700,
        "registration": src.REG,
        "freeze": freeze,
        "sources": [PINS[n] for n in (6678, 6697, 6698, 6699)],
        "seed": SEED,
        "replicates": REPS,
        "metrics": METRICS,
        "heads": READERS,
        "scenarios": src.NAMES,
        "layout": (
            "Mean by model, seed, gate (history, on), trust (old, candidate), reader, "
            "condition, population and metric. Delta is candidate minus old for the internal "
            "reader. History gate path differences average seeds and styles. Center and "
            "interval use dynamic mean reward by model, scenario and scenarioInterval "
            "retain each condition and metric. Resampling is paired within population and "
            "path parity. Check by model, seed and population tests dynamic reward, dynamic "
            "text loss and stable reward. Keep also requires a positive lower bound. "
            "Pass by model, seed, condition and population tests off, best direct across both "
            "trust rules, empty and text loss. Screen requires all three dynamic conditions "
            "and both R6678 intent and general gates, independently of keep. Predictions "
            "test whether source exchange gives the largest dynamic gain and whether any "
            "seed and population miss the required dynamic gain."
        ),
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
