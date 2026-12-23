"""R9032. Fixed paired slots and measurement order for independent branches."""

import numpy as np
import rtm_repair_memodaycenterbank_data as data


def assignment():
    rng = np.random.default_rng(903102)
    a = np.arange(64)
    stale = a.copy()
    for start in (0, 32):
        ids = start + 2 * rng.choice(8, 4, replace=False)
        slots = (ids[:, None] + [0, 1, 16, 17]).ravel()
        stale[slots] ^= 16
    rng = np.random.default_rng(903103)
    return {
        "address": np.stack([a, stale, a]),
        "order": rng.permuted(np.tile(np.arange(3), (3, 32, 1)), axis=-1),
    }


def report():
    return {
        "run": 9032,
        "registration": data.REG,
        "sources": [data.PINS[9031]],
        "seeds": [903102, 903103],
        "layout": "Three assignments, paired swaps within domain and language, internal branch order for batches of eight.",
    }, assignment()


if __name__ == "__main__":
    data.io.save(data.file(9032, "extra"), *report())
