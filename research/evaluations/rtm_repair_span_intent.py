"""R6634. Compare paired activation to the original and lexical controls."""

import numpy as np
import rtm_repair_span_accuracy as acc
import rtm_repair_span_paired as paired
import rtm_repair_span_uncertainty as unc

data = paired.data
io = data.io
PINS = data.PINS
DEST = data.file(6634, "intent")
HEADS = (*paired.HEADS, "original")
CONTROLS = (7, 1, 5, 6)


def stack():
    u = io.load(paired.DEST, PINS[6633])
    old = io.load(paired.old.DEST, PINS[6622])
    return np.concatenate((u["active"], old["active"][:, :1]), axis=1)


def report():
    z = io.load(data.DEST, PINS[6619])
    active = stack()
    r = acc.grade(active, z["language"], z["style"])
    core = r["template"]
    draw = io.load(unc.DEST, PINS[6624])["draw"]
    values = core[:, 0:1, :, :, 2]
    rows = np.concatenate([values, values - core[..., 2][:, CONTROLS]], 1)
    sample = sum(rows[:, :, l, draw[:, l]].sum(-1) for l in (0, 1)) / 12
    delta = r["overall"][:, 0:1, 2] - r["overall"][:, CONTROLS, 2]
    passed = (
        r["rolePass"].all((1, 2))
        & (r["general"][:, 0] <= 1)
        & (delta >= 0.05 - 1.0e-12).all(1)
    )
    return {
        "run": 6634,
        "registration": paired.REG,
        "heads": HEADS,
        "controls": [HEADS[k] for k in CONTROLS],
        "sources": [PINS[i] for i in (6619, 6622, 6624, 6633)],
        "layout": "Rates and matched accuracy on the same templates. Intervals are paired across models and methods, resampling the original six wording and tool combinations per language. First interval is balanced accuracy, then four differences.",
    }, {
        **{
            k: r[k]
            for k in ("overall", "general", "template", "rates", "correct", "rolePass")
        },
        "delta": delta,
        "passed": passed,
        "interval": np.quantile(sample, [0.025, 0.975], axis=-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
