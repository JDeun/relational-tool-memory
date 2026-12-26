"""R8777. Compare queue recurrence to an independent arrival calculation."""

import numpy as np
import rtm_repair_memodayarrival_data as data
from rtm_repair_memodayarrival_check import check


def report():
    panel = data.read(8775)
    s = data.read(8776)
    gaps = panel["gaps"]
    lag = s["lags"]
    cuts = check(panel["steps"], panel["batch"], gaps, lag, s["cuts"])
    v = lag.reshape(len(gaps), 2, 2, 6, 256)
    avg = v.sum(-1) / 256
    for key, expected in (
        ("mean", avg),
        ("p50", np.median(v, axis=-1)),
        ("p95", np.percentile(v, 95, axis=-1)),
        ("first", v[..., ::4].mean(-1)),
        ("final", v[..., 3::4].mean(-1) + 3 * gaps[:, None, None, None]),
    ):
        np.testing.assert_allclose(s[key], expected, atol=1e-9, rtol=1e-10)
    np.testing.assert_array_equal(
        avg[:, :, 1] < avg[:, :, 0], gaps[:, None, None] < cuts
    )
    np.testing.assert_array_equal(
        s["directSerial"], (avg[1:, :, 0, 0] < avg[1:, :, 1, 0]).all(0)
    )
    passed = (
        (cuts[:, 4] > 0)
        & (cuts[:, 4] <= 40)
        & (s["p95"][0, :, 1, 4] < s["p95"][0, :, 0, 4])
        & (s["first"][0, :, 1, 4] > s["first"][0, :, 0, 4])
    )
    np.testing.assert_array_equal(passed, s["expected"])
    return {
        "run": 8777,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8775, 8776)],
        "layout": "Independent break-even gaps and registered arrival prediction.",
    }, {"cuts": cuts, "passed": passed}


if __name__ == "__main__":
    data.io.save(data.file(8777, "verify"), *report())
