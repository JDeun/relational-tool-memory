"""R8327. Evaluate exact one-question strategies by degree of corruption."""

import numpy as np
import rtm_repair_memotimehedge_policy as p
import rtm_repair_memotimeomit_policy as old
from rtm_repair_memopair_observe import draws, present
from rtm_repair_memopair_support import table

io, PINS = p.io, p.PINS
DEST = p.file(8327, "score")
LOCK = "e5560b92e2b699a25f88720f0cbbe62f85e5709431505e494ada14c29a5add17"
SECOND = "b7013d8029a9917a11c3ae1611d2cae2705b12a2d05a830a269f8696bd34cce6"
COMMIT = "aca587eac35156ea40bbac6b80dcacc0cc38d67c"


def evaluate(success, group, seed):
    size = np.array([i.bit_count() for i in range(256)])
    pooled = np.stack([success[size == k].sum(0) for k in range(9)])
    totals = np.bincount(size) * 128
    counts = pooled.sum(1)
    boot = draws(group, seed) @ pooled[:5]
    rates = np.concatenate([counts[:5, None], boot], axis=1) / totals[:5, None, None]
    metrics = np.stack([rates.min(0), rates.mean(0), rates[0]], axis=1)
    delta = metrics[:, :, 0] - metrics[:, :, 1:].max(2)
    ci = np.quantile(delta[1:], [0.025, 0.975], axis=0).T
    passed = (
        (delta[0, :2] >= 0.01).all() and (ci[:2, 0] > 0).all() and delta[0, 2] >= -0.02
    )
    return {
        "counts": counts,
        "totals": totals,
        "performance": metrics[0],
        "delta": delta[0],
        "interval": ci,
        "passed": np.asarray(passed),
    }


def observed(policy, base):
    source = io.load(p.p.old.old.DEST, PINS[8167])
    data = io.load(p.p.DEST, PINS[8272])
    query = policy["choice"].transpose(0, 1, 3, 2)
    response, keep = present(source, data, query)
    reply = response.transpose(0, 1, 3, 2)
    chosen = np.take_along_axis(policy["pick"], reply[..., None], axis=-1)[..., 0]
    success = []
    for j, name in enumerate(p.p.MODELS):
        state = io.load(p.p.file(8273 + j, name), PINS[8273 + j])["states"]
        predicted = table()[chosen[j, ..., None], state[None, :, None, :]]
        match = predicted == base["target"][None, :, None, :]
        success.append((match | ~keep[j].swapaxes(1, 2)).all(-1))
    return reply, np.stack(success)


def previous(base):
    h = io.load(old.DEST, PINS[8323])
    z = io.load(old.file(8324, "score"), PINS[8324])
    j, m, i = np.ogrid[:2, :256, :128]
    y = h["actions"][j, m, i, z["reply"], :, 1:3]
    return ((y == base["target"][None, None, :, :, None]) | ~z["keep"][..., None]).all(
        -2
    )


def report():
    import rtm_repair_memotimemix_policy as second

    if PINS[8326] != LOCK or PINS[8329] != SECOND:
        raise ValueError("Missing two frozen policies")
    io.load(second.DEST, SECOND)
    policy = io.load(p.DEST, LOCK)
    base = io.load(p.p.file(8276, "score"), PINS[8276])
    reply, now = observed(policy, base)
    success = np.concatenate([now, previous(base)], axis=-1)
    rows = [evaluate(r, base["group"], 832604) for r in success]
    return {
        "run": 8327,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (8167, 8272, 8273, 8274, 8276, 8323, 8324, 8326, 8329)
        ],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Four exhaustive pair objectives followed by retain and omit from R8323. Worst, average and intact by model.",
    }, {**p.stack(rows), "reply": reply, "success": success}


if __name__ == "__main__":
    io.save(DEST, *report())
