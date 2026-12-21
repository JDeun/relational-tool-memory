"""R6816. Compare learned forgetting with the strongest fixed alternative."""

import numpy as np
import rtm_repair_hazard_stream as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6816, "decision")
SEED = 681206
REPS = 10_000
EPS = 1e-12
PERIODS = ("before", "changed", "returned", "all", "changedAndReturned")
COMPARISONS = (
    "static",
    "h0",
    "h1024",
    "h256",
    "h64",
    "past",
    "prompt",
    "noInverse",
    "perRequest",
    "cue",
    "repeat",
)
GUARD = ("A-h0", "B-h0", "C-h64", "D-h64", "E-h64")
PRED = ("AB-h64", "CE-h0", "macro-static")


def endpoints(x):
    """Take the full A and B paths and the change plus return for C, D and E."""
    return np.concatenate((x[..., :2, 3], x[..., 2:, 4]), axis=-1)


def contrasts(lead):
    """All three effects use paired differences, including the scenario means."""
    selected = endpoints(lead)
    slow = selected[..., COMPARISONS.index("h0"), :]
    fast = selected[..., COMPARISONS.index("h64"), :]
    guard = np.concatenate((slow[..., :2], fast[..., 2:]), axis=-1)
    effects = np.stack(
        (
            fast[..., :2].mean(-1),
            (slow[..., 2] + slow[..., 4]) / 2,
            selected[..., COMPARISONS.index("static"), :].mean(-1),
        ),
        axis=-1,
    )
    return guard, effects


def interval(draws):
    return np.quantile(draws, [0.025, 0.975], axis=0)


def bootstrap(panel, rng):
    """Pair 16 trajectories within each population on all metrics in one panel."""
    counts = rng.multinomial(16, np.full(16, 1 / 16), size=(REPS, 2))
    weights = counts.reshape(REPS, 32) / 32
    # Put trajectories first. Compute only a few endpoint distributions at once.
    paths = panel.reshape(2, 11, 5, 5, 32).transpose(4, 0, 1, 2, 3)
    flat = paths.reshape(32, -1)
    bands = np.concatenate(
        [interval(weights @ flat[:, i : i + 32]) for i in range(0, flat.shape[1], 32)],
        axis=1,
    ).reshape(2, *paths.shape[1:])
    # The smallest learned-minus-control macro is the advantage against the
    # strongest control in this draw. Select after averaging the five scenarios.
    macro = endpoints(paths).mean(-1)
    draws = (weights @ macro.reshape(32, -1)).reshape(REPS, 2, 11)
    _, effects = contrasts(paths)
    prediction_draws = (weights @ effects.reshape(32, -1)).reshape(REPS, 2, 3)
    return bands, interval(draws.min(-1)), interval(prediction_draws)


def summarize(path):
    if (
        tuple(src.READERS) != ("learned", *COMPARISONS)
        or tuple(src.SCENARIOS) != ("A", "B", "C", "D", "E")
        or path.shape != (2, 2, 12, 5, 2, 2, 16, 5)
        or path.dtype.kind != "f"
        or not np.isfinite(path).all()
        or path.min() < 0
        or path.max() > 1
    ):
        raise ValueError("Invalid path scores or reader order")
    # Damage is averaged within each matched trajectory before resampling.
    levels = np.moveaxis(path.mean(4, dtype=np.float64), -1, -3)
    rate = levels.mean((-2, -1))
    paired = levels[:, :, :1] - levels[:, :, 1:]
    lead = paired.mean((-2, -1))
    guard, effects = contrasts(lead)
    macro = endpoints(rate).mean(-1)
    best = macro[..., 1:].argmax(-1) + 1
    advantage = macro[..., 0] - macro[..., 1:].max(-1)
    rng = np.random.default_rng(SEED)
    panels = [bootstrap(panel, rng) for panel in paired]
    bands, advantage_band, prediction_band = (
        np.stack(values, axis=1) for values in zip(*panels, strict=True)
    )
    # Each guard is a single comparison, so the marginal bounds apply directly.
    guard_band, _ = contrasts(bands)
    return {
        "rate": rate,
        "lead": lead,
        "interval": bands,
        "macro": macro,
        "best": best,
        "advantage": advantage,
        "advantageInterval": advantage_band,
        "guard": guard,
        "guardInterval": guard_band,
        "predictionEffect": effects,
        "predictionInterval": prediction_band,
    }


def decide(advantage, band, guard, effects):
    if (
        advantage.shape != (2, 2)
        or band.shape != (2, 2, 2)
        or guard.shape != (2, 2, 5)
        or effects.shape != (2, 2, 3)
        or any(
            not np.isfinite(z).all() or np.abs(z).max() > 1 + EPS
            for z in (advantage, band, guard, effects)
        )
        or (band[0] > band[1]).any()
    ):
        raise ValueError("Invalid learned hazard contrasts")
    gain = advantage >= 0.003 - EPS
    positive = band[0] > 0
    protect = guard >= -0.003 - EPS
    passed = gain & positive & protect.all(-1)
    return {
        "gain": gain,
        "positive": positive,
        "protect": protect,
        "modelPass": passed,
        "screen": np.asarray(passed.all()),
        "predictions": effects > EPS,
    }


def report():
    verified = io.load(src.file(6815, "verify"), PINS[6815])
    for key in ("passed", "restored"):
        flags = np.asarray(verified.get(key))
        if flags.dtype.kind != "b" or not flags.size or not flags.all():
            raise ValueError("Unverified or unrestored feedback")
    score = io.load(src.file(6814, "score"), PINS[6814])
    out = summarize(score["path"])
    out.update(
        decide(
            out["advantage"],
            out["advantageInterval"],
            out["guard"],
            out["predictionEffect"],
        )
    )
    return {
        "run": 6816,
        "registration": REG,
        "sources": [PINS[n] for n in (6813, 6814, 6815)],
        "freeze": PINS[6813],
        "seed": SEED,
        "replicates": REPS,
        "readers": src.READERS,
        "scenarios": src.SCENARIOS,
        "periods": PERIODS,
        "comparisons": COMPARISONS,
        "guard": GUARD,
        "predictions": PRED,
        "layout": (
            "Rate by panel, model, reader, scenario and period. Lead is learned minus "
            "each comparator. Macro averages A and B all, C through E changedAndReturned. "
            "Best is the first maximizing control in full reader indices 1 to 11. "
            "Advantage subtracts that maximum. Intervals prepend lower and upper 95% "
            "percentile bounds from 16 paired paths per population with reselection "
            "of the strongest macro control per draw. Each model in each panel needs "
            "advantage >= 0.003, lower bound > 0 and all five guards >= -0.003 after "
            "verification and restoration. Guards use h0 in A and B and h64 otherwise. "
            "Predictions test gains over h64 on A and B, h0 on C and E, and static on "
            "the full macro, with equal scenario weights within each contrast."
        ),
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
