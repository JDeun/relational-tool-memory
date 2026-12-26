"""R9056. Candidate banks with nested capacity and paired displacements."""

import numpy as np
import rtm_repair_memodayreroute_data as data


def assignment():
    rng = np.random.default_rng(905502)
    order = np.concatenate([s + rng.permutation(16) for s in (0, 16)])
    groups = order.reshape(16, 2)
    a = np.arange(64)
    stale = a.copy().reshape(32, 2)
    stale[groups[::2]] = stale[groups[::2, ::-1]].copy()
    pools = np.full((4, 64, 32), -1)
    for j, k in enumerate(data.WIDTHS):
        for block in order.reshape(-1, k):
            for lang in (0, 1):
                ids = 2 * np.sort(block) + lang
                pools[j, ids, :k] = ids[None]
    return {
        "address": np.stack((a, stale.ravel(), a)),
        "pools": pools,
        "groups": groups,
    }


def report():
    return {
        "run": 9056,
        "registration": data.REG,
        "sources": [data.PINS[9055]],
        "seed": 905502,
        "widths": data.WIDTHS,
        "layout": "Clean, paired swaps, corrected. Ordered by physical case ID within each pool. No absolute case IDs are used by the similarity rule.",
    }, assignment()


if __name__ == "__main__":
    data.io.save(data.file(9056, "extra"), *report())
