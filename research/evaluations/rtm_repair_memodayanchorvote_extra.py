"""R9065. Build sealed candidate sets. Only the evaluator knows what was removed."""

import numpy as np
import rtm_repair_memodayanchorvote_data as data


def assignment():
    rng = np.random.default_rng(906402)
    pairs = np.concatenate([s + rng.permutation(16) for s in (0, 16)]).reshape(16, 2)
    ids = np.arange(64)
    assigned = ids.copy().reshape(32, 2)
    assigned[pairs[::2]] = assigned[pairs[::2, ::-1]].copy()
    addresses = np.stack([ids, assigned.ravel(), assigned.ravel(), ids])
    pools = np.tile(2 * np.arange(32), (4, 64, 1)) + (ids % 2)[None, :, None]
    stale = np.where(addresses[1] != ids)[0]
    pools[2, stale, stale // 2] += 64
    return {"groups": pairs, "address": addresses, "pools": pools}


def report():
    return {
        "run": 9065,
        "registration": data.REG,
        "sources": [data.PINS[9064]],
        "seed": 906402,
        "layout": "Clean, swapped, swapped with the true option withheld per displaced request, then restored.",
    }, assignment()


if __name__ == "__main__":
    data.io.save(data.file(9065, "extra"), *report())
