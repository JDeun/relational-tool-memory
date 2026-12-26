"""R8779. Freeze common evidence and training labels."""

import numpy as np
import rtm_repair_memodayonestate_data as data


def report():
    obs = data.read(8778)
    seen = obs["probe"]
    first = obs["histories"][:, 0]
    mask = obs["calls"] == 1
    np.testing.assert_array_equal(mask.reshape(8, 8).sum(1), 3)
    np.testing.assert_array_equal(seen[~mask], -1)
    chosen = np.where(
        mask, seen[:, 1] == seen[:, 2], first[:, 1] == first[:, 2]
    ).astype(np.int64)
    np.testing.assert_array_equal(chosen, obs["choice"])
    return {
        "run": 8779,
        "registration": data.REG,
        "sources": [data.PINS[8778]],
        "layout": "One fixed choice per policy. Training states use both source assignments for every order.",
    }, {"choice": chosen}


if __name__ == "__main__":
    data.io.save(data.file(8779, "extra"), *report())
