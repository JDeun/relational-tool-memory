"""R6941. Validate the matched head by enumerating previous and current states."""

import numpy as np
import rtm_repair_canary_data as data
import rtm_repair_canary_verify as independent
import rtm_repair_canaryjoint_policy as src
import rtm_repair_echo_data as echo

io, PINS = src.io, src.PINS
DEST = src.file(6941, "verify")


def verify(count, choice, side, rate):
    packed = np.zeros(independent.PANEL, dtype=np.int8)
    packed[:, :3] = choice
    replay = independent.expected(count, packed, side)[:, :3]
    if rate.shape != replay.shape or not np.isfinite(rate).all():
        raise ValueError("Incomplete scores")
    e = np.abs(rate - replay)
    if e.max() > 1e-12:
        raise ValueError("Incorrect matched score")
    return {
        "maxError": np.asarray(e.max()),
        "checked": np.asarray(rate.size),
        "passed": np.asarray(True),
    }


def report():
    count = io.load(echo.file(6926, "law"), PINS[6926])["count"]
    side, _ = independent.requested(io.load(data.DEST, PINS[6933]))
    choice = io.load(src.DEST, PINS[6939])["choice"]
    rate = io.load(src.file(6940, "score"), PINS[6940])["rate"]
    return {
        "run": 6941,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6933, 6939, 6940)],
        "layout": "Explicit R6938 latent replay with 3 matched controls.",
    }, verify(count, choice, side, rate)


if __name__ == "__main__":
    io.save(DEST, *report())
