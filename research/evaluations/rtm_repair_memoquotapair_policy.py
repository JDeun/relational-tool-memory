"""R8053. Compare the exact input, public features and training path to R8042/43."""

import numpy as np
import rtm_repair_memoquotaact_policy as prior
import rtm_repair_memoquotapair_data as p

io, PINS = p.io, p.PINS
DEST = p.file(8053, "policy")


def matched(old, new):
    for k in (
        "tokens",
        "positions",
        "laneIDs",
        "amountIDs",
        "markers",
        "keys",
        "steps",
        "task",
        "layer",
    ):
        np.testing.assert_array_equal(old[k], new[k], err_msg=k)
    added = {arm + "_encode.3.cross.weight" for arm in ("slot", "external")}
    if set(new) != set(old) | added or any(new[k].shape != (8, 10) for k in added):
        raise ValueError("Unexpected interaction checkpoint")
    for k in old:
        if new[k].shape != old[k].shape:
            raise ValueError("Shape changed: " + k)
    np.testing.assert_allclose(
        old["loss"][:, 0], new["loss"][:, 0], atol=0.0001, rtol=0
    )


def report():
    d = io.load(p.DEST, PINS[8050])
    rows = []
    for j, name in enumerate(p.MODELS):
        old = io.load(p.base.file(8042 + j, name), PINS[8042 + j])
        new = io.load(p.file(8051 + j, name), PINS[8051 + j])
        matched(old, new)
        rows.append(prior.validate(new, d))
    result = {k: np.stack([row[k] for row in rows]) for k in prior.FIELDS}
    result["direct"] = io.load(p.base.file(8044, "policy"), PINS[8044])["direct"]
    return {
        "run": 8053,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8042, 8043, 8044, 8050, 8051, 8052)],
        "arms": p.ARMS,
        "layout": "Same fields, action ordering and direct tables as R8044. Match token inputs and first losses before scoring a single architectural change.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
