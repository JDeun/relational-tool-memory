"""R9439. Read all source weights without labels or evaluation history."""

import numpy as np
import rtm_repair_memodayjointread_data as m
from rtm_repair_memodayjointread_fit import pairs
from rtm_repair_memodaymixfit_fit import blend, heads
from rtm_repair_memodayreflect_linear import predict


def grid(raw, fitted, legacy):
    def all_ticks(states, params, name):
        return np.stack([predict(h, params, name) for h in states]).reshape(9, 16, 16)

    out = np.empty((11, 9, 16, 16), float)
    for j, states in enumerate(pairs(raw, raw["combined"])):
        out[j] = all_ticks(states, fitted, m.ARMS[j])
        if j == 1:
            out[5] = all_ticks(states, fitted, m.ARMS[0])
    x = blend(raw["x"])
    off = np.concatenate((x[4], raw["off"] - x[4]), axis=-1)
    out[6] = predict(off, fitted, m.ARMS[0]).reshape(16, 16)
    for k, states in enumerate((raw["combined"][0], x, blend(raw["z"])), 7):
        out[k] = all_ticks(states, legacy, m.ARMS[k])
    out[10] = out[0, 4]
    return out


def report():
    fitted = m.read(9436)
    legacy = m.previous.read(9389)
    values = [
        grid(m.read(9437 + i), heads(fitted, i), heads(legacy, i)) for i in (0, 1)
    ]
    return {
        "run": 9439,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9389, 9436, 9437, 9438)],
        "arms": m.ARMS,
        "layout": "Model, reader, first-side weight in eighths, context and item. Joint residual coefficients, same-width controls, swapping and disabling the write, legacy single-channel heads and neutral read.",
    }, {"scores": np.stack(values)}


if __name__ == "__main__":
    m.io.save(m.file(9439, "policy"), *report())
