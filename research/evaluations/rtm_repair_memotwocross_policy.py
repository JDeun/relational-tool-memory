"""R8431. Cross every frozen readout with every sealed account selection."""

import numpy as np
import rtm_repair_memotwocross_data as data

ARMS = ("internal", "external", "direct", "off", "shortInternal", "bayes", "archived")


def forecasts(log, raw):
    access = log["access"]
    choice = np.full(access.shape + (len(ARMS),), -1, dtype=np.int8)
    for m, model in enumerate(raw):
        keys, index, _ = data.compress(access[m])
        np.testing.assert_array_equal(model["keys"], keys)
        np.testing.assert_array_equal(model["index"], index)
        logits, live = model["logits"], model["live"]
        if logits.shape != (len(keys), 5, 4) or live.shape != (len(keys), 2, 4):
            raise ValueError("Incomplete crossed readouts")
        if not all(np.isfinite(v).all() for v in (logits, live)):
            raise ValueError("Invalid predicted day")
        values = logits.argmax(-1)
        values[:, :2] = live.argmax(-1)
        w, r, c = np.where(index >= 0)
        item = log["item"][r]
        choice[m, w, r, c, :5] = values[index[w, r, c]]
        choice[m, w, r, c, 5] = log["best"][m, w, r, c, item - 4]
        choice[m, w, r, c, 6] = log["h"][m, w, r, c, item]
    if np.any((choice < 0) != (access[..., None] < 0)):
        raise ValueError("Unrequested answer")
    return {"access": access, "choice": choice}


def report():
    return {
        "run": 8431,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8428, 8429, 8430)],
        "models": data.MODELS,
        "routes": ("independent", "context", "mirroredContext"),
        "arms": ARMS,
        "layout": "Model, history, request, route, reader. Account IDs scoped to each history. Only active requests receive an answer.",
    }, forecasts(data.read(8428), [data.read(n) for n in (8429, 8430)])


if __name__ == "__main__":
    data.io.save(data.file(8431, "policy"), *report())
