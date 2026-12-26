"""R9410. Check joint event reconstruction against exact prefix maxima."""

import numpy as np
import rtm_repair_memodaymirrorbound_data as m
from rtm_repair_memodaymirrorbound_audit import check


def report():
    bank = m.previous.read(9404)
    live = m.previous.read(9405)
    data = m.read(9408)
    score = m.read(9409)
    check(bank, live, data, score)
    observed = bank["affected"][np.arange(128)[:, None], live["order"][:, :7]]
    np.testing.assert_array_equal(data["affected"], observed)
    full = observed.all(-1)
    metrics = score["metrics"]
    for j, mask in enumerate((np.ones_like(full), full, ~full)):
        np.testing.assert_equal(score["count"][j], mask.sum())
        if mask.any():
            np.testing.assert_allclose(
                score["means"][j], metrics[mask].mean(0), atol=1e-12, rtol=0
            )
    np.testing.assert_allclose(metrics[full, 2, 0], 1 / 7, rtol=0, atol=1e-12)
    np.testing.assert_allclose(metrics[full, 2, 1:], 0, rtol=0, atol=1e-12)
    if np.any(metrics[..., 1, None] + 1e-12 < metrics[..., 2:]):
        raise ValueError("Attainable gain above bound")
    return {
        "run": 9410,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9404, 9405, 9408, 9409)],
        "layout": "Exact comparison with sequential without-replacement probabilities and a joint-event enumeration.",
    }, {"reproduced": np.asarray(True), "allSeven": np.asarray(full.sum())}


if __name__ == "__main__":
    m.io.save(m.file(9410, "verify"), *report())
