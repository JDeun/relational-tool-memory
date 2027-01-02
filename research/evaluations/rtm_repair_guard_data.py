"""R6642. Fit on earlier priority tickets and cross-fit their applicability scores."""

import numpy as np
import rtm_repair_ordered_sample as sample
import rtm_repair_span_data as span
import rtm_repair_span_gate as span_gate

io = span.io
PINS = span.PINS
REG = "8caea849d9f521bd52ba78a205277ae25113380d"
MODELS = span_gate.MODELS
SEEDS = (644801, 644802)
probe = span_gate.prior.probe


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-guard-{label}.json"


DEST = file(6642, "data")


def crossfit(x, family):
    """Exclude both roles of each held family and its same-language wordings."""
    x = np.asarray(x, dtype=np.float64)
    family = np.asarray(family)
    if (
        x.ndim != 2
        or x.shape[0] != 120
        or not x.shape[1]
        or not np.isfinite(x).all()
        or family.shape != (48,)
        or family.dtype.kind not in "iu"
        or not np.isin(family, np.arange(6)).all()
        or not (np.bincount(family.astype(int)) == 8).all()
    ):
        raise ValueError("Invalid training rows")
    folds = np.r_[np.tile(family.astype(int) % 3, 2), np.full(24, -1)]
    scores = np.full(120, np.nan)
    y = np.r_[np.ones(48), -np.ones(72)]
    for j in range(3):
        test = folds == j
        train = ~test
        centered = probe.unit(x - x[train].mean(0))
        coef = probe.fit(centered[train], y[train])
        scores[test] = probe.predict(centered[test], coef)
    if not np.isfinite(scores[:96]).all():
        raise ValueError("Incomplete folds")
    return scores[:96].reshape(2, 48)


def report():
    if probe.RIDGE != 0.1 or sample.SEEDS != SEEDS:
        raise ValueError("Changed training specification")
    rows = span.make(span.train, 6563, span.TRAIN)
    original = io.load(span.train.DEST, PINS[6563])
    topic, language, _ = span.keys(original, span.train)
    np.testing.assert_array_equal(rows["family"], original["family"])
    np.testing.assert_array_equal(rows["language"], language)
    np.testing.assert_array_equal(rows["style"], (rows["family"] + 2 * language) % 3)
    prefix = io.load(span.DEST, PINS[6619])["prefix"]
    np.testing.assert_array_equal(rows["prefix"], prefix[:120])

    parts = io.load(sample.source.previous.score.channel.DEST, PINS[6412])
    mass = io.load(sample.source.DEST, PINS[6441])["mass"][0]
    draws = [sample.training(seed, topic, mass, parts) for seed in SEEDS]
    row, ids, target = [np.stack(a) for a in zip(*draws, strict=True)]
    if (
        row.shape != (2, 4096)
        or ids.shape != (2, 4096, 2)
        or target.shape != row.shape
        or not np.isfinite(target).all()
    ):
        raise ValueError("Invalid paired draws")
    held = io.load(span_gate.DEST, PINS[6622])["score"][:, 0, :96]
    training = []
    for j, name in enumerate(MODELS):
        n = 6620 + j
        x = np.asarray(
            io.load(span.file(n, name), PINS[n])["middle_mean"], dtype=np.float64
        )
        if x.ndim != 2 or x.shape[0] != 240:
            raise ValueError("Expected two blocks of 120 prefixes")
        training.append(crossfit(x[:120], rows["family"]))
        prediction = span_gate.prior.fit(x)[0]
        np.testing.assert_allclose(prediction[:96], held[j], rtol=0, atol=1e-10)
    rows.update(
        row=row,
        ids=ids,
        target=target,
        trainScore=np.stack(training),
        heldScore=held.reshape(2, 2, 48),
    )
    return {
        "run": 6642,
        "registration": REG,
        "sources": [PINS[n] for n in (6412, 6441, 6563, 6619, 6620, 6621, 6622)],
        "models": MODELS,
        "seeds": SEEDS,
        "ridge": probe.RIDGE,
        "layout": "R6563 training tickets with R6619 instructions. Draws use the first R6441 population. Raw scores by model, role (priority then literal) and ticket. Training folds omit families with the same remainder modulo three and retain all ordinary questions. Held scores come directly from R6622.",
    }, rows


if __name__ == "__main__":
    io.save(DEST, *report())
