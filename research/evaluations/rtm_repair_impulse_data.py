"""R6835. Public observations for a learned midstream intervention."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "9b301df699ff9fe1517974b738c6b24e2a2ba807"
MODELS = ("qwen", "gemma")
SCALE = 0.05
READERS = (
    "internal",
    "tangent",
    "middle",
    "off",
    "neutral",
    "uniform",
    "rotated",
    "contrast",
    "episode",
    "relation",
    "bad",
    "restore",
)
CONTROLS = ("tangent", "middle", "off", "neutral", "uniform", "rotated", "contrast")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-impulse-{label}.json"


DEST = file(6835, "data")


def targets(bank):
    from rtm_repair_outcome_past import learn

    bit = bank["bit"].copy()

    def refit():
        return learn(bank["history"], bank["action"], bit)["p"]

    p = refit()
    bit[0, 0, 0] = 1 - bit[0, 0, 0]
    wrong = refit()
    bit[0, 0, 0] = 1 - bit[0, 0, 0]
    restored = refit()
    np.testing.assert_array_equal(bank["p"], p)
    np.testing.assert_array_equal(p, restored)
    np.testing.assert_array_equal(p[:, 1:], wrong[:, 1:])
    return p, wrong, restored


def report():
    import rtm_repair_contrast_data as c
    import rtm_repair_outcome_past as past

    observed = io.load(c.DEST, PINS[6828])
    pred = io.load(c.file(6831, "policy"), PINS[6831])
    p, bad, restored = targets(io.load(past.DEST, PINS[6806]))
    np.testing.assert_array_equal(p, observed["p"])
    new = {k: observed[k] for k in ("index", "groups", "history", "prompt")}
    new.update(
        p=p,
        badP=bad,
        restoredP=restored,
        middle=pred["probability"][:, 4],
        contrast=pred["probability"][:, 0],
    )
    return {
        "run": 6835,
        "registration": REG,
        "sources": [PINS[n] for n in (6806, 6828, 6831)],
        "models": MODELS,
        "layout": "Development prompts and previously observed channels only. Original, one flipped outcome at [0,0,0] and corrected priority estimates. Two existing comparison probabilities from R6831. No target priorities or utilities.",
    }, new


if __name__ == "__main__":
    io.save(DEST, *report())
