"""R9025. Freeze preparation and serving order. SQL is replayed for each arm."""

import numpy as np
import rtm_repair_memodayrate_data as data


def report():
    rng = np.random.default_rng(902405)
    return {
        "run": 9025,
        "registration": data.REG,
        "sources": [data.PINS[9024]],
        "seeds": [902404, 902405],
        "layout": "Prepare four banks separately. Shuffle five paths per world. No answers.",
    }, {
        "setupOrder": np.random.default_rng(902404).permutation(np.arange(1, 5)),
        "order": np.stack([rng.permutation(5) for _ in range(4)]),
    }


if __name__ == "__main__":
    data.io.save(data.file(9025, "extra"), *report())
