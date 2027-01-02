"""R8529. Freeze the same thirteen predictions for each view without labels."""

import numpy as np
import rtm_repair_memodayanchor_data as data
from rtm_repair_memodaycontext_policy import _days, _model, _signs


def view(raw, index):
    if index not in range(3) or any(v.shape[0] != 3 for v in raw.values()):
        raise ValueError("Expected three input paths")
    return {k: v[index] for k, v in raw.items()}


def report():
    orders = data.read(8526)
    test = _days(orders["test"], (32, 2))
    signs = _signs(orders["train"], orders["trainY"])
    models = [data.read(n) for n in (8527, 8528)]
    outputs = [[_model(view(raw, i), test, signs) for raw in models] for i in range(3)]
    return {
        "run": 8529,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8526, 8527, 8528)],
        "paths": data.PATHS,
        "models": data.MODELS,
        "arms": data.ARMS,
        "seeds": data.SEEDS,
        "layout": "R8522 arm and row layout, with a leading view axis on prediction and ridge margins. Shared signs from training outcomes. Contrast controls use differences of the same two representations.",
    }, {
        "prediction": np.stack([[p for p, _ in row] for row in outputs]),
        "ridge": np.stack([[m for _, m in row] for row in outputs]),
        "signs": signs,
    }


if __name__ == "__main__":
    data.io.save(data.file(8529, "policy"), *report())
