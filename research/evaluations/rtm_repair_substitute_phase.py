"""R6584. Direction recovery after each unannounced switch."""

import numpy as np
import rtm_repair_substitute_score as score

io = score.io
PINS = score.PINS
stream = score.stream
DEST = stream.file(6584, "phase")


def recovery(weight, mode):
    side = np.arange(stream.PATHS) % 2
    ix = np.broadcast_to(side[:, None, None], weight.shape[:-1] + (1,))
    x = np.take_along_axis(weight, ix, axis=-1)[..., 0]
    expected = np.where(mode, 1, -1)
    ok = (x * expected[:, None, None, :] > 0).reshape(*x.shape[:-1], 3, 240)
    block = np.lib.stride_tricks.sliding_window_view(ok, 8, axis=-1).all(-1)
    lag = np.where(block.any(-1), block.argmax(-1), 240)
    return lag, ok.mean(-1)


def report():
    z = io.load(stream.DEST, PINS[6579])
    u = io.load(score.policy.DEST, PINS[6581])
    y = io.load(score.DEST, PINS[6582])
    lag, agreement = recovery(u["weight"], z["replacement"])
    return {
        "run": 6584,
        "registration": stream.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6579, 6581, 6582)],
        "layout": "By rule, scenario, population, path, phase. Lag = first zero-based start of eight consecutive correct signs for high-rewrite source. Censor failures at 240. Agreement uses all requests. Mean success instead uses uninspected requests only by model, rule, scenario, phase.",
    }, {"lag": lag, "correct": agreement, "meanSuccess": y["phase"].mean((3, 4))}


if __name__ == "__main__":
    io.save(DEST, *report())
