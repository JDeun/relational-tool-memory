"""R7144. Pair original and residual choices with the same measured late signal."""

import numpy as np
import rtm_repair_followon_data as src
import rtm_repair_freshtrust_policy as previous
from rtm_repair_farbank_check import _STAGED

io, PINS, base = src.io, src.PINS, previous.base
DEST = src.file(7144, "policy")
METHODS = (
    *previous.METHODS,
    "residual",
    "residualEarly",
    "uncentered",
    "ungated",
    *(f"residualEarly+{n}s" for n in base.GAINS),
)
DIRECT = previous.DIRECT
EXTERNAL = (*previous.EXTERNAL, *range(51, 55))


def extend(logits, group, signal):
    if (
        logits.shape != (40, 128, 2, 2)
        or group.shape != (128,)
        or signal.shape != (128,)
    ):
        raise ValueError("Missing or unpaired interventions")
    margins = base.margin(logits)
    predicted = base.vote(margins).astype(np.int8)
    fused = margins[36] + np.array(base.GAINS)[:, None] * signal
    residual = predicted[19:27]
    late = predicted[[3, *range(27, 34)]]
    values = np.vstack([margins[[19, 36, 37, 38]], fused])
    expected = logits[np.where(group == 2, 20, 19), np.arange(128)]
    targets = np.stack([expected, logits[19], logits[19]])
    actual = logits[[34, 35, 39]]
    restore = np.array(
        [
            np.max(abs(actual.astype(float) - targets)),
            np.count_nonzero(
                predicted[[34, 35, 39]] != base.vote(base.margin(targets))
            ),
        ]
    )
    return values, residual, late, restore


def decide(raw, labels, weight, rows, order, variant, group, signal):
    first = dict(raw)
    for name in _STAGED:
        first[name] = raw[name][:19]
    _, damaged, initial, checks, errors, extra, restore = previous.decide(
        first, labels, weight, rows, order, variant, group, signal
    )
    additions, residual, late, repair = extend(raw["logits"], group, signal[0])
    values = np.vstack([initial, additions])
    return (
        base.vote(values).astype(np.int8),
        damaged,
        values,
        checks,
        errors,
        extra,
        restore,
        residual,
        late,
        repair,
    )


def predict(source, start):
    data = io.load(source.DEST, PINS[start])
    route = data["index"][:, :2].copy()
    h = data["historyIndex"]
    labels, weight, rows = base.readers(
        data["historyExample"], data["example"], route, data["receipt"], h
    )
    signal = previous.strength(data["gram"], route, rows, data["beta"])
    result = []
    for j, name in enumerate(source.MODELS):
        raw = io.load(source.file(start + 1 + j, name), PINS[start + 1 + j])
        result.append(
            decide(
                raw, labels, weight, rows, data["order"], h[:, 3], route[:, 0], signal
            )
        )
    choice, damaged, values, checks, errors, extra, restore, residual, late, repair = (
        np.stack(z) for z in zip(*result, strict=True)
    )
    passed = (
        (checks[:, :3] <= 0.002).all(1)
        & (checks[:, 3:6] == 0).all(1)
        & (errors <= [1e-8, 0, 1e-8, 0]).all(1)
        & (restore <= [0.002, 0]).all(1)
        & (repair <= [0.002, 0]).all(1)
    )
    return {
        "choice": choice,
        "damaged": damaged,
        "values": values,
        "checks": checks,
        "errors": errors,
        "extra": extra,
        "restore": restore,
        "passed": passed,
        "weight": weight,
        "readers": rows,
        "labels": labels,
        "signal": signal,
        "residual": residual,
        "late": late,
        "repair": repair,
    }


def report():
    return {
        "run": 7144,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7141, 7142, 7143)],
        "methods": METHODS,
        "direct": DIRECT,
        "afterEarly": EXTERNAL,
        "damaged": base.DAMAGED,
        "layout": "Model, method and ticket. First 47 readouts as in R7135 then residual, residual early, uncentered, ungated, and residual early with four external gains. Residual and late consist of eight states each. Repair checks local change and both residual restorations. Stages 3 and 5 and all damaged internal reads use learned beta. Reader 17 uses the original hybrid. External overlays use s for learned scores, u for the original. Restore includes stages 15 and 18. Eight signed signal rows in state order ++ -- -+ +- 0+ +0 0- -0.",
    }, predict(src, 7141)


if __name__ == "__main__":
    io.save(DEST, *report())
