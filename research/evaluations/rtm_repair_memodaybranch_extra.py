"""R8744. Reconstruct a one-bit memory exclusively from queried evidence."""

import numpy as np
import rtm_repair_memodaybranch_data as data


def report():
    obs = data.read(8743)
    initial, follow = obs["histories"].transpose(1, 0, 2)
    used = obs["calls"].astype(bool)

    def bit(v):
        a, b, z = v.T
        if not ((a == z) ^ (b == z)).all():
            raise ValueError("Ambiguous shipping evidence")
        return (z == b).astype(np.int64)

    first, second = bit(initial), bit(follow)
    np.testing.assert_array_equal(first != second, used)
    assert (obs["probe"][~used] == -1).all()
    source = first.copy()
    source[used] = bit(obs["probe"][used])
    np.testing.assert_array_equal(source, obs["choice"])
    return {
        "run": 8744,
        "registration": data.REG,
        "sources": [data.PINS[8743]],
        "arms": data.ARMS,
        "layout": "Only a source index enters the write. Fresh date pairs appear in separate suffixes.",
    }, {
        "first": first,
        "choice": source,
        "conflict": used,
        "damaged": 1 - source,
        "restored": source.copy(),
    }


if __name__ == "__main__":
    data.io.save(data.file(8744, "extra"), *report())
