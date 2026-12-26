"""R8461. Freeze sixteen stream decisions before scoring the hidden days."""

import numpy as np
import rtm_repair_memodayalarm_data as data
from rtm_repair_memodayalarm_grade import ARMS
from rtm_repair_memodayflow_bayes import estimate


def report():
    panel = data.panel(data.read(8458))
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
    choice[..., 12:] = controls
    for model, run in enumerate((8459, 8460)):
        logits = data.read(run)["logits"]
        if logits.shape != (3, n, 12, 4) or not np.isfinite(logits).all():
            raise ValueError(
                "Expected twelve finite four-day forecasts per order and seed"
            )
        choice[model, ..., :12] = logits.argmax(axis=-1)
    return {
        "run": 8461,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8458, 8459, 8460)],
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
    data.io.save(data.file(8461, "policy"), *report())
