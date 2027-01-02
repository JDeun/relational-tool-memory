"""R6725. Verify interventions, raw responses, state reconstruction and exact scoring."""

import numpy as np
import rtm_repair_switchboard_score as score
import rtm_repair_switchboard_verify as check

src = score.src
io, PINS = src.io, src.PINS
DEST = src.file(6725, "audit")


def report():
    w = io.load(src.DEST, PINS[6721])
    u = io.load(src.file(6722, "policy"), PINS[6722])
    r = io.load(src.file(6723, "revise"), PINS[6723])
    z = io.load(score.DEST, PINS[6724])
    result = check.check(w, u)
    np.testing.assert_array_equal(result["paid"], 96)
    np.testing.assert_allclose(result["error"], 0, atol=1e-12, rtol=0)
    # Invert serialized results independently, without reading route or key.
    values = z["catalog"][np.arange(6)[:, None, None], w["variant"]]
    mask = z["target"][..., None] == values[..., None, :]
    np.testing.assert_array_equal(mask.sum(-1), 1)
    key = mask.argmax(-1)
    np.testing.assert_array_equal(key, z["key"])
    np.testing.assert_array_equal(z["exact"], u["codes"] == key)
    for name in ("bad", "fixed"):
        np.testing.assert_array_equal(z[name], r[name] == key)
    np.testing.assert_array_equal(r["fixedMax"], 0)
    np.testing.assert_array_equal(r["wrongMax"][..., :37], 0)
    np.testing.assert_array_equal(z["fixed"], z["exact"][2, 3])
    result["matches"] = mask.sum((-1, -2, -3))
    return {
        "run": 6725,
        "registration": src.REG,
        "freeze": PINS[6723],
        "sources": [PINS[k] for k in (6721, 6722, 6723, 6724)],
        "layout": "Checked policy interventions, raw receipts and joint posterior errors by path. Unique inverse matches of serialized output by scenario, family and path.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
