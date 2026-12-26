"""R7033. Lock every short-prompt decision before computing expected utility."""

import numpy as np
import rtm_repair_channelpilot_policy as original
import rtm_repair_plainbind_data as src

io, PINS = src.io, src.PINS
reader = original.reader
DEST = src.file(7033, "policy")


def controls(raw):
    lengths = raw["promptTokens"]
    if (
        lengths.shape != (128,)
        or (lengths <= 0).any()
        or not np.array_equal(lengths, raw["routeTokens"])
    ):
        raise ValueError("Unmatched short prompts")
    for name in ("blankStatusChange", "blankChange"):
        if raw[name].any():
            raise ValueError("Disabled write changed hidden states")
    return np.max(abs(raw["blankLogits"].astype(float) - raw["routeLogits"]))


def report():
    data = io.load(src.DEST, PINS[7030])
    grid = io.load(original.DEST, PINS[7027])["grid"]
    captures = [
        io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7031)
    ]
    delta = np.array([controls(c) for c in captures])
    out = reader.decisions(data, captures, data["coef"], grid)
    out["noHookDelta"] = delta
    return {
        "run": 7033,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7027, 7030, 7031, 7032)],
        "methods": reader.METHODS,
        "layout": "Same R7027 direction grid and R7015 decision layout. Shared writes now at description and request ends. Blank uses the same positions but no writes. Route omits hooks on identical tokens. NoHookDelta compares blank vs route logits.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
