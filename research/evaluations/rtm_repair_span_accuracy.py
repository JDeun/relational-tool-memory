"""R6623. Paired applicability accuracy by language and question wording."""

import numpy as np
import rtm_repair_span_data as data

io = data.io
PINS = data.PINS
DEST = data.file(6623, "accuracy")
METHODS = (
    "middle_mean",
    "middle_last",
    "mlpInput_mean",
    "middle_diff",
    "trigrams",
    "lengths",
    "on",
    "off",
)
METRICS = ("action", "literal", "balanced", "both")
CONTROLS = (1, 4)


def grade(active, language, style):
    """Score matched action and literal decisions, keeping general questions separate."""
    active, language, style = map(np.asarray, (active, language, style))
    if active.shape != (2, 8, 120) or active.dtype.kind != "b":
        raise ValueError("Expected binary decisions by model, method and held question")
    if (
        language.shape != (48,)
        or style.shape != (48,)
        or not np.isin(language, (0, 1)).all()
        or not np.isin(style, np.arange(6)).all()
    ):
        raise ValueError("Expected language and wording for each of 48 tickets")
    cell = 6 * language.astype(int) + style.astype(int)
    if not (np.bincount(cell, minlength=12) == 4).all():
        raise ValueError("Each wording must occur on four tickets per language")

    correct = np.stack([active[..., :48], ~active[..., 48:96]], -1)
    paired = correct.all(-1)
    metrics = np.concatenate(
        [correct, correct.mean(-1, keepdims=True), paired[..., None]], -1
    )
    order = np.argsort(cell)
    template = metrics[:, :, order].reshape(2, 8, 2, 6, 4, 4).mean(-2)
    rates = template.mean(-2)
    overall = metrics.mean(-2)
    general = active[..., 96:].sum(-1)
    delta = overall[:, 0:1, 2] - overall[:, CONTROLS, 2]
    role_pass = rates[:, 0, :, :2] >= 0.80
    advantage = delta >= 0.05 - 1e-12
    passed = role_pass.all((1, 2)) & (general[:, 0] <= 1) & advantage.all(-1)
    return {
        "correct": correct,
        "paired": paired,
        "template": template,
        "rates": rates,
        "overall": overall,
        "general": general,
        "delta": delta,
        "rolePass": role_pass,
        "advantage": advantage,
        "passed": passed,
        "pass": np.asarray(passed.all()),
    }


def report():
    z = io.load(data.file(6619, "data"), PINS[6619])
    y = io.load(data.file(6622, "gate"), PINS[6622])
    score = y["score"]
    if score.shape != (2, 8, 120) or not np.isfinite(score).all():
        raise ValueError("Invalid held scores")
    np.testing.assert_array_equal(y["active"], score > 0)
    return {
        "run": 6623,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6619, 6622)],
        "methods": METHODS,
        "controls": [METHODS[i] for i in CONTROLS],
        "metrics": METRICS,
        "layout": "Rates by model, method, English or Korean and metric. Template adds wording before metric. Overall combines languages. Both means both roles correct on the same ticket. General counts false activations out of 24. Delta compares overall balanced accuracy of middle_mean against each control. Passed is per model and pass requires both.",
    }, grade(y["active"], z["language"], z["style"])


if __name__ == "__main__":
    io.save(DEST, *report())
