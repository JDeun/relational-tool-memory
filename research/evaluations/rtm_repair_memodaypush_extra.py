"""R8814. Freeze common evidence and deterministic method ordering."""

import numpy as np
import rtm_repair_memodaypush_data as data


def report():
    obs = data.read(8813)
    seen = obs["probe"]
    first = obs["histories"][:, 0]
    mask = obs["calls"] == 1
    np.testing.assert_array_equal(mask.reshape(8, 8).sum(1), 3)
    np.testing.assert_array_equal(seen[~mask], -1)
    chosen = np.where(
        mask, seen[:, 1] == seen[:, 2], first[:, 1] == first[:, 2]
    ).astype(np.int64)
    np.testing.assert_array_equal(chosen, obs["choice"])
    order = np.stack(
        [np.random.default_rng(881303 + j).permutation(4) for j in range(8)]
    )
    return {
        "run": 8814,
        "registration": data.REG,
        "sources": [data.PINS[8813]],
        "layout": "One fixed choice per policy. Shuffled schedule per template block, direct, copy, push and copy contrast.",
    }, {"choice": chosen, "order": order}


if __name__ == "__main__":
    data.io.save(data.file(8814, "extra"), *report())
