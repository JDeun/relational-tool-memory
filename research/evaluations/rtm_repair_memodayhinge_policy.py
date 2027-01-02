"""R9695. Frozen evidence routing and order for the first partially shared twin."""

import numpy as np
import rtm_repair_memodayhinge_data as m
from rtm_repair_memodayutility_seal import routes


def policy(old, site, reply, prob, seed):
    unique, key = routes(old, site, reply, prob)
    ix = (unique[:, 0] * 3 + 1 + unique[:, 1]).astype(np.uint8)[key]
    prior = np.broadcast_to(
        (7 + old).astype(np.uint8)[:, None, None, None, :], ix.shape
    )
    chosen = np.arange(32)
    steps = ix[0, 1, chosen // 16, :, chosen].T.copy()
    rng = np.random.default_rng(seed)
    order = (
        np.stack([rng.permutation(7) for _ in range(640)])
        .astype(np.uint8)
        .reshape(5, 4, 32, 7)
    )
    return {"indices": ix, "prior": prior, "steps": steps, "order": order}


def report():
    data = m.read(9694)
    return m.meta(
        9695,
        [9694],
        "Bank times three plus source. Pooled historical choice is stored separately. First partial history for all four timing phases.",
        seed=970101,
    ), policy(
        data["old"], *(data[k][..., 0, :] for k in ("site", "reply", "prob")), 970101
    )


if __name__ == "__main__":
    m.io.save(m.file(9695, "policy"), *report())
