"""R8267. Compare spending one local intervention on a stored or a current case."""

import numpy as np
import rtm_repair_memoauditwhich_policy as p
from rtm_repair_memoauditwhich_metrics import metrics
from rtm_repair_memoquotaact_cases import LANES, accepts
from rtm_repair_memotopic_cases import TRANSPORTS

io, PINS = p.io, p.PINS
LOCK = "3d2c5858cf65ae40ba17cc3edf9499a5fc1a0c4cab6882c7165b4ab9a5cfdbe9"
COMMIT = "d931821eb8c753722a5cd8a23ee38b17d0177a26"
DEST = p.file(8267, "score")


def historical(kind, receipt, transport, lane):
    # Training requests use the north service while evaluation requests use south.
    args = TRANSPORTS[int(transport)], "north", LANES[int(lane)]
    a, b, c, d = [int(accepts(*args, 2 + int(v), args[2], 7)) for v in receipt[:4]]
    q = int(receipt[4])
    if not accepts(*args, 2 + q, args[2], 6 + q) or [a, b, c, d] != list(receipt[:4]):
        raise ValueError("Historical approval does not reproduce")
    return int((q, a ^ b, c ^ d, (a ^ b) == (c ^ d))[kind // 2]) ^ (kind % 2)


def inspect_record(source, h, call):
    a, b, c, d, q = source["bits"][:128].transpose(2, 0, 1)
    states = 4 * q + 2 * (a ^ b) + (c ^ d)
    bits = np.empty((2, 128), int)
    for m, i in np.ndindex(2, 128):
        ix = int(h["index"][m, i])
        if not 0 <= ix < 128:
            raise ValueError("Not a training case")
        (pos,) = np.flatnonzero(states[ix] == h["choice"][m, i])
        bits[m, i] = call(
            int(source["kind"][ix]),
            source["bits"][ix, pos].copy(),
            source["transport"][ix],
            source["lane"][ix],
        )
    return bits


def paths(h, reply, observed):
    # Each arm receives exactly its selected observation. No current reply in past.
    error = h["stored"] != observed[None]
    past = np.where(error[..., None, None], h["past"][::-1], h["past"])
    present = np.stack(
        [a[np.arange(2)[:, None], np.arange(128), reply] for a in h["current"]]
    )
    chosen = np.where(h["audit"][None, ..., None, None], past, present)
    return np.stack([chosen, present, past], axis=-2)


def report():
    if PINS.get(8266) != LOCK:
        raise ValueError("Check priorities not frozen")
    h = io.load(p.DEST, LOCK)
    z = io.load(p.p.file(8258, "score"), PINS[8258])
    source = io.load(p.p.old.old.DEST, PINS[8167])
    observed = inspect_record(source, h, historical)
    a = paths(h, z["reply"], observed)
    result = metrics(a, z["target"], z["keep"], z["group"])
    result.update(observed=observed, audited=h["audit"].sum(1))
    return {
        "run": 8267,
        "registration": p.REG,
        "sources": [PINS[8167], PINS[8258], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Current or historical local check, one observed by each policy. Error probabilities .1, .5 (primary), .9. Disagreement on the historical record identifies an all-or-none polarity flip.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
