"""R8692. Check timed decisions against the locked panel without consulting truth."""

import numpy as np
import rtm_repair_memodayfresh_data as data


def report():
    x = data.read(8688)
    pred = data.prior.read(8685)["prediction"][:, 0]
    idx = np.arange(256)
    account, state = np.divmod(x["order"], 4)
    expected = pred[:, data.COLUMNS][:, :, idx, account, state]
    actual = []
    for n in (8690, 8691):
        raw = data.read(n)
        for k in ("order", "plan"):
            np.testing.assert_array_equal(raw[k], x[k])
        np.testing.assert_array_equal(raw["calls"], np.full(4, 864))
        actual.append(raw["timedPred"].swapaxes(0, 1).reshape(4, 256))
    observed = np.stack(actual)
    return {
        "run": 8692,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8685, 8688, 8690, 8691)],
        "arms": data.ARMS,
        "layout": "Same requests, predictions in canonical arm order, independent lookup of earlier outputs. No accuracy join.",
    }, {
        "observed": observed,
        "expected": expected,
        "valid": (observed == expected).all(-1),
    }


if __name__ == "__main__":
    data.io.save(data.file(8692, "policy"), *report())
