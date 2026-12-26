"""R6624. Paired, language-stratified bootstrap over question wordings."""

import numpy as np
import rtm_repair_span_data as data

io = data.io
PINS = data.PINS
SEED = 662401
REPS = 10000
DEST = data.file(6624, "uncertainty")
METRICS = ("balanced", "vs_middle_last", "vs_trigrams", "both")


def bootstrap(template):
    """Draw six wordings per language, sharing draws across roles and readers."""
    template = np.asarray(template, dtype=float)
    if template.shape != (2, 8, 2, 6, 4) or not np.all(
        (template >= 0) & (template <= 1)
    ):
        raise ValueError("Expected paired wording rates for two languages")
    primary = template[:, 0, :, :, 2]
    rows = np.stack(
        [
            primary,
            primary - template[:, 1, :, :, 2],
            primary - template[:, 4, :, :, 2],
            template[:, 0, :, :, 3],
        ],
        1,
    )
    rng = np.random.default_rng(SEED)
    draw = rng.integers(6, size=(REPS, 2, 6))
    sample = sum(rows[:, :, lang, draw[:, lang]].sum(-1) for lang in range(2)) / 12
    return {
        "draw": draw.astype(np.int8),
        "center": rows.mean((-2, -1)),
        "sample": sample,
        "interval": np.quantile(sample, [0.025, 0.975], axis=-1),
    }


def report():
    y = io.load(data.file(6623, "accuracy"), PINS[6623])
    result = bootstrap(y["template"])
    expected = np.column_stack(
        [y["overall"][:, 0, 2], y["delta"], y["overall"][:, 0, 3]]
    )
    np.testing.assert_allclose(result["center"], expected, rtol=0, atol=1e-12)
    return {
        "run": 6624,
        "registration": data.REG,
        "sources": [PINS[6623]],
        "seed": SEED,
        "reps": REPS,
        "metrics": METRICS,
        "layout": "Center by model and metric. Sample adds replicate last. Interval prepends the 2.5 and 97.5 percentiles. Draw contains six wording indices with replacement per replicate and language, shared across models and comparisons. Both roles and four tickets stay together. Conditional on the observed ticket assignments. General questions excluded.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
