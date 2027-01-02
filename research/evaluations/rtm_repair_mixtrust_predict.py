"""R6768. Share paid bit streams and blend only from previous responses."""

from time import perf_counter

import numpy as np
import rtm_repair_mixtrust_data as data
import rtm_repair_switchboard_policy as policy

src = data.src
io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6768, "predict")
TIME = 42


def answer(seen, flip, reply, fixed, reset):
    start = perf_counter()
    prob, like = src.experts.replay(seen, flip, reply)
    ready = perf_counter()
    update = src.adaptive(like, reset)
    timed = perf_counter()
    constants = [np.full_like(update, x) for x in (fixed, 1.0, 0.0, 0.5)]
    weight = np.stack((update, *constants))
    chosen = []
    times = []
    for w in weight:
        tic = perf_counter()
        chosen.append(src.choose(prob, w))
        times.append(perf_counter() - tic)
    return (
        prob,
        like,
        weight,
        np.stack(chosen),
        np.array([ready - start, timed - ready, *times]),
    )


def predict(w, fixed, reset):
    u = policy.policy(w["seen"], src.old.receipt.observer(w, w["book"]))
    x = w["seen"]
    f = u["flip"][2]
    r = u["reply"][2].copy()
    prob, like, weight, codes, elapsed = answer(x, f, r, fixed, reset)
    r[..., TIME] ^= 1
    _, _, wrong, bad, _ = answer(x, f, r, fixed, reset)
    np.testing.assert_array_equal(weight[..., : TIME + 1], wrong[..., : TIME + 1])
    np.testing.assert_array_equal(codes[..., : TIME + 1, :], bad[..., : TIME + 1, :])
    options = w["book"][np.arange(6)[:, None], w["variant"][..., TIME], 2 + TIME % 2]
    raw = u["raw"][2, ..., TIME]
    if not ((raw[..., None] == options).sum(-1) == 1).all():
        raise ValueError("Ambiguous receipt")
    r[..., TIME] = raw == options[..., 1]
    np.testing.assert_array_equal(r, u["reply"][2])
    _, _, back, repaired, _ = answer(x, f, r, fixed, reset)
    ok = np.array_equal(back, weight) and np.array_equal(repaired, codes)
    return {
        **u,
        "prob": prob,
        "like": like,
        "weight": weight,
        "choice": codes,
        "badChoice": bad,
        "badWeight": wrong,
        "fixedChoice": repaired,
        "fixedWeight": back,
        "restored": np.asarray(ok),
        "seconds": elapsed,
    }


def report():
    a = io.load(data.DEST, PINS[6767])
    tuning = io.load(src.DEST, PINS[6766])
    rows = [
        predict(
            src.old.prev.unpack(a, j), float(tuning["fixed"]), float(tuning["reset"])
        )
        for j in (0, 1)
    ]
    return {
        "run": 6768,
        "registration": REG,
        "sources": [PINS[k] for k in (6722, 6766, 6767)],
        "readers": src.NAMES,
        "time": TIME,
        "layout": "Panel first. Prob and like from the structured and factorized readers. Weight on structured before the current paid receipt. Choice by reader, scenario, library, path, time and service. Full recovery from reversing a single receipt transcription error at t=42. Seconds per panel for both experts, updating adaptive weights and each of five otherwise identical blends. Fixed weights need no update or lookahead.",
    }, {k: np.stack([x[k] for x in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
