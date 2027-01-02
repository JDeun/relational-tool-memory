"""R8065. Freeze predictions after isolating the quantity minibatch change."""

import numpy as np
import rtm_repair_memoquotaact_policy as prior
import rtm_repair_memoquotabatch_data as p

io, PINS = p.io, p.PINS
DEST = p.file(8065, "policy")
SOURCES = (8057, 8058, 8059, 8062, 8063, 8064)


def matched(old, new):
    """Keep lane batches, model inputs and nonlearned decisions fixed."""
    if set(old) != set(new):
        raise ValueError("Changed capture fields")
    for name, previous in old.items():
        if new[name].shape != previous.shape or new[name].dtype != previous.dtype:
            raise ValueError(f"Changed layout for {name}")
    for name in (
        "tokens",
        "positions",
        "writePositions",
        "laneIDs",
        "amountIDs",
        "markers",
        "keys",
        "task",
        "layer",
    ):
        np.testing.assert_array_equal(new[name], old[name], err_msg=name)
    lane = new["task"] == 0
    before, after = old["steps"], new["steps"]
    np.testing.assert_array_equal(after[lane], before[lane], err_msg="lane batches")
    if np.array_equal(after[~lane], before[~lane]):
        raise ValueError("Quantity batches did not change")
    for start in range(0, 64, 16):
        cycle = slice(start, start + 16)
        quantity = ~lane[cycle]
        np.testing.assert_array_equal(
            np.sort(after[cycle][quantity].ravel()),
            np.sort(before[cycle][quantity].ravel()),
            err_msg="quantity examples per cycle",
        )
    # Both arms still start on the same lane batch before any update.
    np.testing.assert_allclose(
        new["loss"][:, 0], old["loss"][:, 0], atol=1e-4, rtol=0, equal_nan=False
    )
    for name in ("off", "text"):
        arm = p.ARMS.index(name)
        np.testing.assert_array_equal(
            new["pred"][:, arm], old["pred"][:, arm], err_msg=name
        )


def report():
    d = io.load(p.DEST, PINS[8062])
    previous = io.load(p.base.file(8059, "policy"), PINS[8059])
    rows = []
    for j, model in enumerate(p.MODELS):
        old = io.load(p.base.file(8057 + j, model), PINS[8057 + j])
        new = io.load(p.file(8063 + j, model), PINS[8063 + j])
        matched(old, new)
        np.testing.assert_array_equal(old["pred"], previous["pred"][j])
        rows.append(prior.validate(new, d))
    result = {k: np.stack([row[k] for row in rows]) for k in prior.FIELDS}
    result["direct"] = previous["direct"]
    return {
        "run": 8065,
        "registration": p.REG,
        "sources": [PINS[n] for n in SOURCES],
        "arms": p.ARMS,
        "layout": "R8059 fields and direct tables. Check unchanged inputs, write positions, lane batches, quantity coverage, first losses and disabled and text decisions. Both learned paths use the new R8062 schedule.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
