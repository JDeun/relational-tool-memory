"""R8754. Hold the choice of source fixed before receiving locker outputs."""

import numpy as np
import rtm_repair_memodaytransfer_data as data


def report():
    obs = data.read(8753)
    calls = obs["calls"]
    eq = np.testing.assert_array_equal
    eq(calls.reshape(3, 8, 8).sum(2), 3)
    first = obs["histories"][:, 0]
    seen = obs["probe"]
    chosen = np.where(
        calls == 1, seen[:, :, 1] == seen[:, :, 2], first[:, 1] == first[:, 2]
    ).astype(np.int64)
    eq(chosen, obs["choice"])
    eq(seen[calls == 0], -1)
    return {
        "run": 8754,
        "registration": data.REG,
        "sources": [data.PINS[8753]],
        "layout": "Primary choice controls the opposite and rebuilt probes. Both possible readings are captured independently.",
    }, {
        "choice": chosen[0],
        "all": chosen,
        "first": (first[:, 1] == first[:, 2]).astype(np.int64),
    }


if __name__ == "__main__":
    data.io.save(data.file(8754, "extra"), *report())
