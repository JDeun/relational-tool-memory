"""R7135. Lock choices from learned and frozen hand-specified readouts."""

import numpy as np
import rtm_repair_freshtrust_data as src
import rtm_repair_orientfit_fit as learned
import rtm_repair_reliant_policy as base

io, PINS = src.io, src.PINS
DEST = src.file(7135, "policy")
METHODS = (
    *base.METHODS[:20],
    *(x.replace("u", "s") for x in base.METHODS[20:32]),
    "learned",
    "legacyBoth",
    "legacyLate",
    *base.METHODS[20:32],
)
DIRECT = (0, 1, *range(6, 28), 32, *range(35, 43))
EXTERNAL = (*range(28, 32), *range(43, 47))


def strength(gram, route, readers, beta):
    if route.shape != (128, 2) or readers.shape != (6, 12, 128) or beta.shape != (20,):
        raise ValueError("Expected routes, frozen string scores and query coefficients")
    slots = 2 * route[:, 0] + route[:, 1]
    evidence = learned.orientation(gram)
    out = []
    for i, (left, right) in enumerate([*src.STATES, [0, -1], [-1, 0]]):
        x = readers[i, :4].T if i < 6 else -readers[i - 2, :4].T
        parts = np.split((left * right) * evidence[slots], 3, axis=-1)
        design = np.hstack([x, base.vote(x), *(x * y for y in parts)])
        out.append(np.tanh((design @ beta) / 2))
    return np.stack(out)


def decide(raw, labels, weight, rows, order, variant, group, signal):
    # Keep the old direct baselines including their unmodified margins.
    _, damaged, values, checks, errors = base.decisions(
        raw, labels, weight, rows, order, variant, group
    )
    margins = base.margin(raw["logits"])
    if margins.shape != (19, 128):
        raise ValueError("Missing controls")
    overlay = margins[:3, None] + np.array(base.GAINS)[None, :, None] * signal[0]
    values = np.vstack(
        [values[:20], overlay.reshape(12, 128), signal[0], margins[16:18], values[20:]]
    )
    stage = [5, 6, 7, 8, 9, 10, 13, 14]
    errors[2] = max(
        abs(raw["strength"][stage] - signal).max(),
        abs(raw["strength"][16:18] - rows[0, -1]).max(),
    )
    errors[3] = (base.vote(raw["strength"][stage]) != base.vote(signal)).sum()
    top = base.vote(margins).astype(np.int8)
    restore = np.array(
        [
            abs(raw["logits"][[15, 18]] - raw["logits"][5]).max(),
            (top[[15, 18]] != top[5]).sum(),
        ]
    )
    return (
        base.vote(values).astype(np.int8),
        damaged,
        values,
        checks,
        errors,
        top[13:15],
        restore,
    )


def report():
    data = io.load(src.DEST, PINS[7132])
    route = data["index"][:, :2].copy()
    h = data["historyIndex"]
    labels, weight, rows = base.readers(
        data["historyExample"], data["example"], route, data["receipt"], h
    )
    signal = strength(data["gram"], route, rows, data["beta"])
    result = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7133 + j, name), PINS[7133 + j])
        result.append(
            decide(
                raw, labels, weight, rows, data["order"], h[:, 3], route[:, 0], signal
            )
        )
    choice, damaged, values, checks, errors, extra, restore = (
        np.stack(z) for z in zip(*result, strict=True)
    )
    passed = (
        (checks[:, :3] <= 0.002).all(1)
        & (checks[:, 3:6] == 0).all(1)
        & (errors <= [1e-8, 0, 1e-8, 0]).all(1)
        & (restore <= [0.002, 0]).all(1)
    )
    return {
        "run": 7135,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7132, 7133, 7134)],
        "methods": METHODS,
        "direct": DIRECT,
        "afterEarly": EXTERNAL,
        "damaged": base.DAMAGED,
        "layout": "Model, method and ticket. Stages 3 and 5 and all damaged internal reads use learned beta. Reader 17 uses the original hybrid. External overlays use s for learned scores, u for the original. Restore includes stages 15 and 18. Eight signed signal rows in state order ++ -- -+ +- 0+ +0 0- -0.",
    }, {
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
    }


if __name__ == "__main__":
    io.save(DEST, *report())
