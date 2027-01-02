"""R6718. Audit paid questions, causal forecasts and original action values."""

import numpy as np
import rtm_repair_bitprobe_audit as audit
import rtm_repair_bitprobe_score as score

src = score.src
io = src.io
PINS = src.PINS
DEST = src.file(6718, "verify")


def report():
    w = io.load(src.DEST, PINS[6715])
    u = io.load(score.pred.DEST, PINS[6716])
    z = io.load(score.DEST, PINS[6717])
    result = audit.check(w, score.pred.inputs(), u)
    cases = src.old.load(6441, "source-mass")["cases"]
    point = src.old.load(6402, "focus-score")["point"]
    family = src.old.load(6587, "replica-data")["family"][w["ticket"]]
    topic = src.old.load(6596, "replica-score")["topic"][w["ticket"]]
    err = np.empty((3, 5, 2, 32))
    for s, g in np.ndindex(5, 2):
        freq = cases[g, w["clean"][s, g]]
        pr = freq / freq.sum(-1, keepdims=True)
        val = np.zeros((32, 720, 2))
        for i, j in np.ndindex(2, 2):
            mass = pr[..., 0, i] * pr[..., 1, j]
            high = np.where(topic[g] == 0, i, 1 - j)
            val += mass[..., None] * point[family[g], :, high]
        choice = u["action"][:, :, s, g]
        p = np.where(
            choice == 1, val[..., 0], np.where(choice == -1, val[..., 1], val.mean(-1))
        )
        for path in range(32):
            lo, hi = w["onset"][g, path], w["end"][g, path]
            for h, (k, sl) in enumerate(
                zip(
                    ("full", "middle", "after"),
                    (slice(None), slice(lo, hi), slice(hi, hi + 48)),
                    strict=True,
                )
            ):
                err[h, s, g, path] = np.max(
                    abs(p[:, :, path, sl].mean(-1) - z[k][:, :, s, g, path])
                )
            mass = u["prob"][:, s, g, path, lo + 48 : hi].mean(1)
            np.testing.assert_allclose(
                mass, z["settled"][:, s, :, g, path], atol=1e-12, rtol=0
            )
    np.testing.assert_allclose(err, 0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(result["paid"], 360)
    np.testing.assert_array_equal(
        z["binCount"][[0, 1, 2]],
        np.broadcast_to(np.array([0, 360, 180])[:, None, None, None], (3, 5, 2, 32)),
    )
    result.update(payError=err)
    return {
        "run": 6718,
        "registration": src.REG,
        "freeze": PINS[6716],
        "sources": [PINS[k] for k in (6402, 6441, 6587, 6596, 6701, 6715, 6716, 6717)],
        "layout": "Forecast error and budget by policy, mechanism, group, path. Maximum absolute payoff difference over readers and rules for full, changed and first 48 after recovery.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
