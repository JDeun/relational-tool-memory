"""R6940. Grade matched explicit-plus-internal acquisition on the same tasks."""

import numpy as np
import rtm_repair_canary_data as data
import rtm_repair_canaryjoint_policy as src
import rtm_repair_echo_data as echo

io, PINS = src.io, src.PINS
LOCK = "ff7fbafa0f6ea743216f20d70a60f497b59ea2bd36eb5e5273e67a8ab1a0f45a"
COMMIT = "67f3a905e941d81b85313e3162b8d93ed2e173b2"
DEST = src.file(6940, "score")


def grade(law, choice, side):
    if choice.shape != (2, 3, 2, 2, 2, 64, 2) or not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Incomplete intervention scores")
    hits = np.empty_like(choice, dtype=float)
    for s, k in np.ndindex(2, 2):
        weak = (side != s).astype(int)
        mu = law["mu"][k, weak]
        post = choice[:, :, :, s] @ law["mass"][k, 2]
        hits[:, :, :, s, :, :, k] = 0.5 + 0.5 * post * mu * np.array([-1, 1])[:, None]
    return hits


def screen(rate, old, pair):
    visible = rate.mean((2, 3, 4, 6))
    before = old.mean((2, 3, 4, 6))
    all_scores = np.concatenate((visible[:, :2], before[:, 1:11]), axis=1)

    def gap(scores):
        m = scores.mean(-1)
        return m[:, 0] - m[:, 1:].max(1)

    diff = gap(all_scores)
    leave = np.stack([gap(all_scores[:, :, (pair != k).all(-1)]) for k in range(8)])
    mean = visible.mean(-1)
    return {
        "mean": mean,
        "overInside": mean[:, 0] - before[:, 0].mean(-1),
        "overRemoval": mean[:, 0] - mean[:, 1],
        "overRetrain": mean[:, 0] - before[:, 2].mean(-1),
        "gap": diff,
        "leave": leave,
        "unique": (diff >= 0.01 - 1e-12) & (leave.min(0) > 1e-12),
    }


def report():
    if LOCK != PINS[6939]:
        raise ValueError("Invalid forecasts")
    law = io.load(echo.file(6926, "law"), PINS[6926])
    pair = io.load(data.DEST, PINS[6933])["pair"]
    prior = io.load(data.file(6937, "score"), PINS[6937])
    choice = io.load(src.DEST, LOCK)["choice"]
    rate = grade(law, choice, prior["side"])
    return {
        "run": 6940,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6933, 6937, 6939)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "layout": "R6937 axes. Explicit receipt signs are unchanged. OverRetrain compares the head trained on two locations with explicit input.",
    }, {"rate": rate, **screen(rate, prior["rate"], pair)}


if __name__ == "__main__":
    io.save(DEST, *report())
