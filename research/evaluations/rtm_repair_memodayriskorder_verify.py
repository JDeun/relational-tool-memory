"""R8762. Exhaustively check all 256 patterns, separately from grouped allocation."""

import numpy as np
import rtm_repair_memodayriskorder_data as data
from rtm_repair_memodayriskorder_check import independent


def report():
    obs, score = data.read(8760), data.read(8761)
    x = np.array(
        [[independent(float(p), float(q)) for q in obs["error"]] for p in obs["switch"]]
    )
    np.testing.assert_allclose(x, score["expected"], atol=1e-11, rtol=1e-13)
    threshold = score["threshold"][0] / score["threshold"][1]
    y = independent(threshold, 0.0)
    np.testing.assert_allclose(y[2, 0], y[3, 0], rtol=1e-12)
    right, spent = np.moveaxis(x, -1, 0)
    eq = np.testing.assert_array_equal
    diff = right[:, :, 3] - right[:, :, 2]
    np.testing.assert_allclose(score["gap"], diff, atol=1e-11)
    eq(
        score["noninferior"],
        (right[:, :, 4] + 1e-10 >= right[:, :, 2:4].max(2))
        & (right[:, :, 5] + 1e-10 >= right[:, :, 4]),
    )
    eq(
        score["strict"],
        (right[:, :, 5] - right[:, :, 4] > 1e-10) & (spent[:, :, 5] < 3 - 1e-10),
    )
    np.testing.assert_allclose(spent[:, :, 1:5], 3.0, atol=1e-11)
    return {
        "run": 8762,
        "registration": data.REG,
        "sources": [data.PINS[8760], data.PINS[8761]],
        "layout": "Checked all masks and the crossover under the fixed observation law. Not measured model performance.",
    }, {
        "ranking": score["noninferior"].all(axis=0),
        "selective": np.asarray(score["strict"].any()),
        "changesSign": np.asarray((diff[0] < 0).all() and (diff[-1] > 0).all()),
    }


if __name__ == "__main__":
    data.io.save(data.file(8762, "verify"), *report())
