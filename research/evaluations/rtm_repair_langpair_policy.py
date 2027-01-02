"""R7021. Reuse the original decisions and freeze three matched language conditions."""

import numpy as np
import rtm_repair_langpair_data as src
import rtm_repair_rolepanel_policy as trained

io, PINS = src.io, src.PINS
dev = trained.dev
DEST = src.file(7021, "policy")


def select(raw, i):
    if i not in range(3):
        raise ValueError("Unknown translation condition")
    for key, x in raw.items():
        if x.shape[:1] != ((6,) if key.startswith("ordinary") else (3,)):
            raise ValueError("Changed panel dimension")
    return {key: (x if key.startswith("ordinary") else x[i]) for key, x in raw.items()}


def stack(items):
    if len(items) != 4 or any(row.keys() != items[0].keys() for row in items):
        raise ValueError("Need all four conditions")
    return {key: np.stack([row[key] for row in items]) for key in items[0]}


def report():
    data = io.load(src.DEST, PINS[7018])
    original = io.load(trained.DEST, PINS[7015])
    reference = io.load(src.previous.DEST, PINS[7012])
    for key in reference.keys() - {"route", "prompt"}:
        np.testing.assert_array_equal(data[key], reference[key])
    np.testing.assert_array_equal(data["coef"], original["coef"])
    frozen = [original]
    raw = [
        io.load(src.file(n, name), PINS[n]) for n, name in enumerate(src.MODELS, 7019)
    ]
    for i in range(3):
        panel = {**data, "route": data["route"][i], "prompt": data["prompt"][i]}
        measured = [select(r, i) for r in raw]
        frozen.append(dev.decisions(panel, measured, panel["coef"], original["grid"]))
    return {
        "run": 7021,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7012, 7015, 7018, 7019, 7020)],
        "methods": dev.METHODS,
        "panels": src.PANELS,
        "layout": "R7015 decisions with an added leading panel dimension. Original predictions are unchanged. The other three panels share fixed role and sign weights and use new GB10 activations.",
    }, stack(frozen)


if __name__ == "__main__":
    io.save(DEST, *report())
