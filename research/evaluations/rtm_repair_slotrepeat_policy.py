"""R6922. Forecast new requests with R6911/12 heads and R6916 reliabilities."""

import numpy as np
import rtm_repair_dispatch_policy as text
import rtm_repair_slotread_data as archive
import rtm_repair_slotread_policy as base
import rtm_repair_slotrepeat_data as src
import rtm_repair_slottrust_policy as trust

io, PINS = src.io, src.PINS
DEST = src.file(6922, "policy")
METHODS = ("inside", "direct", "literal", "remove", "lexical")


def gate(choice, lex, accuracy, lexacc, c):
    if choice.shape != (10, 2, 2, 64, 4):
        raise ValueError("Wrong frozen policy")
    # No-write ablation keeps both the learned weights and calibration
    # from the internal reader. Only the physical status writes disappear.
    np.testing.assert_array_equal(choice[:4, :, 0], choice[:4, :, 1])
    votes = choice[:4, :, 0, :, 1:3] * np.array([-1, 1])
    p = trust.posterior(votes, lex, accuracy[[0, 1, 2, 0]], lexacc)
    return p, trust.action(p, c, methods=5, size=64)


def report():
    data = io.load(src.DEST, PINS[6919])
    cal = io.load(trust.DEST, PINS[6916])
    lex = base.vote(text.lexical(data["route"][:, 0]))
    out = []
    for j, name in enumerate(src.MODELS):
        run = io.load(src.file(6920 + j, name), PINS[6920 + j])
        weights = io.load(archive.file(6911 + j, name), PINS[6911 + j])
        choice = base.vote(base.apply_frozen(data, run, weights, 0, 64))
        p, action = gate(
            choice, lex, cal["accuracy"][j], cal["lexAccuracy"], cal["correlation"]
        )
        if run["ordinaryError"].shape != (6,):
            raise ValueError("Missing bypass")
        passed = run["ordinaryError"].max() <= 0.002 and np.array_equal(
            run["ordinaryFirst"], run["ordinaryLast"]
        )
        out.append((choice, p, action, passed))
    results = {
        k: np.stack(v)
        for k, v in zip(
            ("choice", "probability", "gated", "bypass"),
            zip(*out, strict=True),
            strict=True,
        )
    }
    return {
        "run": 6922,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6911, 6912, 6916, 6919, 6920, 6921)],
        "methods": METHODS,
        "layout": "Base as R6913 for 64 tickets. Gated as R6916 with an extra physical removal control before lexical. No training, calibration or access to evaluation sides.",
    }, results


if __name__ == "__main__":
    io.save(DEST, *report())
