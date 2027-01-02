"""R6750 and R6753. Exact sensitivity to exchanges within population and parity."""

import numpy as np
import rtm_repair_allswap_score as src

GATES = ("history", "order", "on", "off")
HELD_GATES = ("ridge", "lexical", "raw", "on", "off")
HEADS = ("off", "internal", "linear", "tanh", "tangent", "tangentFit", "empty")
EPS = 1e-12


def pairings():
    """Enumerate perfect matchings once, taking the first free recipient first."""
    donor = np.empty(8, dtype=np.int8)

    def fill(free):
        if not free:
            yield donor.copy()
            return
        i, *others = free
        for j in others:
            donor[i], donor[j] = j, i
            yield from fill([k for k in others if k != j])

    return np.stack(list(fill(range(8))))


def _validate(table, held):
    if (
        table.shape != (2, 2, 5 if held else 4, 7, 4, 2, 2, 8, 8, 4)
        or table.dtype.kind != "f"
        or not np.isfinite(table).all()
    ):
        raise ValueError("Expected complete exchange tables")
    own, other, gain, flip = np.moveaxis(table, -1, 0)
    if any(x.min() < -EPS or x.max() > 1 + EPS for x in (own, other, flip)):
        raise ValueError("Invalid recovery or text change probability")
    if (
        np.max(np.abs(own - own[..., :1])) > EPS
        or np.max(np.abs(own - other - gain)) > EPS
        or np.max(np.abs(flip - flip.swapaxes(-2, -1))) > EPS
        or np.any(np.diagonal(flip, axis1=-2, axis2=-1))
        or np.max(np.abs(np.diagonal(gain, axis1=-2, axis2=-1))) > EPS
    ):
        raise ValueError("Inconsistent recipient rewards or exchange effects")
    for control in (table[:, :, -1], table[:, :, :, 0], table[:, :, :, 6]):
        if np.any(control[..., 2:] != 0):
            raise ValueError("An answer without history changed")


def _passes(x):
    return np.stack((x[..., 0] >= 0.001 - EPS, x[..., 1] <= 0.01 + EPS), -1)


def decide(table, held=False):
    _validate(table, held)
    # Combine conditions before evaluating a matching. A recipient cannot have
    # a different donor in the strong and irregular conditions.
    x = table[:, :, :, :, :2].mean(4, dtype=np.float64)
    ordered = ~np.eye(8, dtype=bool)
    mean = x[..., ordered, :].mean((4, 5, 6))
    donor = pairings()
    # The indicator matrix includes both directed edges of each of four pairs.
    weight = (donor[..., None] == np.arange(8)) / 8.0
    effects = np.einsum("...ijm,kij->...km", x[..., 2:], weight, optimize=True)
    np.testing.assert_allclose(effects.mean((4, 5, 6)), mean[..., 2:], atol=EPS, rtol=0)
    # Population and parity can have distinct matchings. Optimize each metric
    # separately, without assuming a single exchange attains both extremes.
    gain, flip = effects[..., 0], effects[..., 1]
    worst_index = np.stack((gain.argmin(-1), flip.argmax(-1)), -1)
    best_index = np.stack((gain.argmax(-1), flip.argmin(-1)), -1)
    worst = np.stack((gain.min(-1), flip.max(-1)), -1).mean((4, 5))
    best = np.stack((gain.max(-1), flip.min(-1)), -1).mean((4, 5))
    mean_pass = _passes(mean[..., 2:])
    passed = _passes(worst)
    check = passed[:, :, 0, 1]
    model = check.all((1, 2))
    gap = mean[:, :, 0, 1, 2] - mean[:, :, 0, 4, 2]
    close = (np.abs(gap.mean(1)) < 0.01 - EPS).all()
    if held:
        reduced = mean[:, :, 2, 1, 3] - mean[:, :, 0, 1, 3]
        predictions = [(reduced.mean(1) > EPS).all(), not check[..., 1].all(), close]
    else:
        predictions = [
            (mean_pass[:, :, 0, 1] == [True, False]).all(),
            (check == [True, False]).all(),
            close,
        ]
    return {
        "donor": donor,
        "mean": mean,
        "worst": worst,
        "best": best,
        "worstIndex": worst_index,
        "bestIndex": best_index,
        "meanPass": mean_pass,
        "pass": passed,
        "check": check,
        "modelPass": model,
        "screen": np.asarray(model.all()),
        "gap": gap,
        "predictions": np.asarray(predictions),
    }


def report(held=False):
    score, label = (6751, "held-") if held else (6748, "")
    verify = score + 1
    src.io.load(src.file(verify, label + "verify"), src.PINS[verify])
    x = src.io.load(src.file(score, label + "score"), src.PINS[score])
    predictions = (
        "Both models reduce seed-mean text changes versus raw. At least one "
        "model misses worst-case text protection on at least one seed."
        if held
        else "Only recovery passes in all primary cells under the mean, then "
        "under the worst matching."
    )
    return {
        "run": score + 2,
        "registration": src.REG,
        "sources": [src.PINS[n] for n in (score, verify)],
        "gates": HELD_GATES if held else GATES,
        "heads": HEADS,
        "layout": (
            "Mean by model, seed, gate, head and field (own, exchanged, gain, "
            "text flip) over all ordered off-diagonal exchanges. Strong and "
            "irregular are averaged before matching. Worst and best end in "
            "gain and text flip, optimized separately. Index arrays insert "
            "population and parity before those two fields and select rows of "
            "donor, a map from recipient to donor among eight local paths. "
            "MeanPass and pass test mean and worst effects. Check selects "
            "the first gate and internal head. Both seeds must pass per model. "
            "These ranges describe fixed paths, not sampling uncertainty. "
            "Gap is mean internal gain minus shared tangent gain by model and "
            "seed. Predictions in order. " + predictions + " Both model-specific "
            "seed-mean gaps have magnitude below one percentage point."
        ),
    }, decide(x["table"], held)


if __name__ == "__main__":
    src.io.save(src.file(6750, "decision"), *report())
