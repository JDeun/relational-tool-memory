"""R9465. Reproduce the duplicate-history reader without present copy labels."""

import numpy as np
import rtm_repair_memodaycopyprior_data as m
from rtm_repair_memodaycopyprior_kernel import estimate, history_weight


def policy(history, old, site, copy, reply):
    out = np.empty((*site.shape[:-1], 5, 32))
    prior = np.array(
        [history_weight(int(np.count_nonzero(a[:, 0] != a[:, 1]))) for a in history]
    )
    for idx in np.ndindex(site.shape[:-1]):
        out[idx] = estimate(
            history[idx[0]], old[idx[0]], site[idx], copy[idx], reply[idx]
        )
    if not ((out >= 0) & (out <= 1)).all():
        raise ValueError("Invalid probabilities")
    return out, prior


def report():
    bank = m.read(9463)
    raw = m.read(9464)
    p, prior = policy(
        bank["history"], bank["old"], raw["site"], raw["copy"], raw["reply"]
    )
    np.testing.assert_allclose(p, raw["prob"], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(p > 0.5, raw["prob"] > 0.5)
    return {
        "run": 9465,
        "registration": m.REG,
        "sources": [m.PINS[9463], m.PINS[9464]],
        "layout": "History-only probability of high copying and bit-packed decision to change old direction. Replays every measured posterior using only the transcript.",
    }, {"high": prior, "decision": np.packbits(p > 0.5, axis=-1)}


if __name__ == "__main__":
    m.io.save(m.file(9465, "policy"), *report())
