"""R8467. Freeze twenty-four stream decisions before scoring the hidden days."""

import numpy as np
import rtm_repair_memodaytune_data as data
from rtm_repair_memodayflow_bayes import estimate
from rtm_repair_memodaytune_grade import ARMS


def report():
    panel = data.panel(data.read(8464))
    length = data.TEST[2]
    n = data.TEST[1] * length
    if n != 8192 or panel["item"].shape != (n,):
        raise ValueError("Expected 128 complete streams of 64 orders")
    # Both filters process the same test streams. Only their assumed rates
    # differ. Neither receives the current delivery day or regime label.
    test = estimate(panel, *data.TEST[2:])
    train_bayes = estimate(panel, length, 1 / 32, 0.1, 0.9)["filter"]
    archive = panel["h"][np.arange(n), panel["item"]]
    controls = np.column_stack(
        (
            archive,
            test["static"].argmax(axis=-1),
            train_bayes.argmax(axis=-1),
            test["filter"].argmax(axis=-1),
        )
    )
    choice = np.empty((2, 3, n, len(ARMS)), dtype=np.int8)
    choice[..., 20:] = controls
    for model, run in enumerate((8465, 8466)):
        logits = data.read(run)["logits"]
        if logits.shape != (3, n, 20, 4) or not np.isfinite(logits).all():
            raise ValueError(
                "Expected twenty finite four-day forecasts per order and seed"
            )
        choice[model, ..., :20] = logits.argmax(axis=-1)
    return {
        "run": 8467,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8464, 8465, 8466)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": (
            "Backbone, training seed, stream-major order and reader. The four "
            "shared controls are the archived day, a static test-law forecast, "
            "a causal filter assuming training rates and a causal filter assuming "
            "test rates. Prior is the test-law high-retention probability before "
            "the current receipts."
        ),
    }, {"choice": choice, **test, "trainBayes": train_bayes}


if __name__ == "__main__":
    data.io.save(data.file(8467, "policy"), *report())
