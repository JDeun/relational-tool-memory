"""R5894. Compare a matched nonlinear baseline and bound selective trust in fixed readouts."""

import numpy as np
import rtm_identifier_metrics as metrics
import rtm_identifier_trial as trial
import rtm_retrieval_nonlinear as ext
import rtm_retrieval_oracle as oracle
import rtm_retrieval_score as primary

base = ext.base
io = ext.io
DEST = base.data.prior.file(5894, "nonlinear-score")


def report():
    pin = base.locks.PINS
    initial = io.load(base.DEST, pin[5890])
    main = io.load(primary.DEST, pin[5891])
    v = io.load(ext.DEST, pin[5893])
    np.testing.assert_array_equal(v["prob"][:, 0], initial["prob"][:, 0])
    m = v["mask"]
    np.testing.assert_array_equal(m[:, :, 0], initial["mask"][:, :, 0])
    for i in range(2):
        np.testing.assert_array_equal(
            m[i, 0], base.primary.inspect.plan(v["prob"][i])["mask"]
        )
    events = trial.execute(m.reshape(-1, 2, 48), source=base.data, digest=base.OBS)
    for k in ("truth", "targets"):
        np.testing.assert_array_equal(main[k], events[k])
    reply = events["reply"].reshape(*m.shape[:-1], 2, 48)
    rows = [
        metrics.metrics(v["prob"][i], m[i, j], reply[i, j], events["truth"])
        for i, j in np.ndindex(2, 2)
    ]
    raw = {
        k: np.stack([row[k] for row in rows]).reshape(2, 2, *rows[0][k].shape)
        for k in ("before", "post", "delta", "se", "tool", "passes")
    }
    np.testing.assert_array_equal(raw["tool"][:, :, 0], main["tool"][:, :, 0])
    estimates = [
        oracle.limits(
            initial["prob"][i, :3, 0],
            events["truth"][0, 0],
            initial["mask"][i, 0, 1, 0],
        )
        for i in range(2)
    ]
    raw.update(
        {"oracle_" + k: np.stack([v[k] for v in estimates]) for k in estimates[0]}
    )
    np.testing.assert_allclose(
        raw["oracle_cost"][:, 0, 0], main["post"][:, 0, 1], atol=1e-12, rtol=0
    )
    return {
        "run": 5894,
        "registration": ext.REG,
        "source": pin[5893],
        "primary": pin[5891],
        "models": base.primary.MODELS,
        "arms": ["internal", "tanhExternal"],
        "rules": base.primary.RULES,
        "beatsNonlinear": bool(raw["passes"][:, 0, 1].all()),
        "axes": "oracle_cost and oracle_gain: model,fixed direct checks or clairvoyant checks,off or off+on or off+on+swap. Not implementable without labels.",
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
