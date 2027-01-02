"""R8407. Freeze the forecast at the chosen account before expected days are read."""

import numpy as np
import rtm_repair_memotwofetch_data as data

ARMS = (
    "internal",
    "external",
    "direct",
    "off",
    "shortInternal",
    "bayesIndependent",
    "bayesContext",
    "bayesLast",
    "bayesCharacter",
    "bayesHybrid",
    "bayesRule",
    "bayesFirst",
)


def forecasts(log, raw):
    access = log["access"]
    physical = np.concatenate([np.repeat(access[..., :1], 5, axis=2), access], axis=2)
    choices = np.full(physical.shape, -1, dtype=np.int8)
    target = log["item"] - 4
    choices[:, :768, 5:] = np.take_along_axis(
        log["best"][:, :768], target[None, :, None, None], axis=-1
    )[..., 0]
    for j, v in enumerate(raw):
        rows = np.flatnonzero(access[j, :, 0] >= 0)
        np.testing.assert_array_equal(rows, v["rows"])
        if v["logits"].shape != (len(rows), 5, 4) or not np.isfinite(v["logits"]).all():
            raise ValueError("Missing predicted day")
        # Use the actual full forward for the internal and external intervention.
        chosen = v["logits"].argmax(-1)
        chosen[:, :2] = v["live"].argmax(-1)
        choices[j, rows, :5] = chosen
    if not np.array_equal(choices < 0, physical < 0):
        raise AssertionError("Output and SQL read disagree")
    return {"access": physical, "choice": choices}


def report():
    log = data.read(8404)
    return {
        "run": 8407,
        "registration": data.REG,
        "sources": [data.PINS[i] for i in range(8404, 8407)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": "Physical SQL ID and day code per request. -1 for no access. First five readers share the primary route's receipts with bayesIndependent.",
    }, forecasts(log, [data.read(n) for n in (8405, 8406)])


if __name__ == "__main__":
    data.io.save(data.file(8407, "policy"), *report())
