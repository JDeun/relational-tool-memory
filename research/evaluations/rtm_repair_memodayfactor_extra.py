"""R8804. Freeze common evidence and training labels."""

import numpy as np
import rtm_repair_memodayfactor_data as data


def report():
    obs = data.read(8803)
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
        "run": 8804,
        "registration": data.REG,
        "sources": [data.PINS[8803]],
        "layout": "One fixed choice per policy. All four comparisons share this decision.",
    }, {"choice": chosen}


if __name__ == "__main__":
    data.io.save(data.file(8804, "extra"), *report())
