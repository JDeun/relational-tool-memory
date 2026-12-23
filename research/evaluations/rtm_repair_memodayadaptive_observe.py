"""R8772. Reveal final outcomes only after the complete decision log is pinned."""

import numpy as np
import rtm_repair_memodayadaptive_data as data


def report():
    truth = data.generate(1)
    lock = data.read(8771)
    np.testing.assert_array_equal(
        lock["seen"], np.where(lock["calls"], truth["probe"], -1)
    )
    if np.any(truth["a"] == truth["b"]):
        raise ValueError("Uninformative reservation")
    return {
        "run": 8772,
        "registration": data.REG,
        "sources": [data.PINS[8770], data.PINS[8771]],
        "layout": "True source, diagnostic offers and realized probe side. Regime per batch is available only for retrospective scoring.",
    }, truth


if __name__ == "__main__":
    data.io.save(data.file(8772, "observe"), *report())
