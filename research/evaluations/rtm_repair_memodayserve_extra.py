"""R8764. Freeze common evidence and deterministic method ordering."""

import numpy as np
import rtm_repair_memodayserve_data as data


def report():
    obs = data.read(8763)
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
        [np.random.default_rng(876303 + j).permutation(12) for j in range(8)]
    )
    return {
        "run": 8764,
        "registration": data.REG,
        "sources": [data.PINS[8763]],
        "layout": "One fixed choice per policy. Shuffled schedule per template block, arm code is 6 * batch + method.",
    }, {"choice": chosen, "order": order}


if __name__ == "__main__":
    data.io.save(data.file(8764, "extra"), *report())
