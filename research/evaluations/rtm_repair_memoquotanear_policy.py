"""R8059. Freeze actions after checking write placement and unaffected controls."""

import numpy as np
import rtm_repair_memoquotaact_policy as prior
import rtm_repair_memoquotanear_data as p

io, PINS = p.io, p.PINS
DEST = p.file(8059, "policy")
SOURCES = (8051, 8052, 8053, 8056, 8057, 8058)


def matched(old, new):
    """Only the internal residual writes move. Text stays at the four markers."""
    if set(new) != set(old) | {"writePositions"} or "writePositions" in old:
        raise ValueError("Expected one additional writePositions array")
    for name, previous in old.items():
        if new[name].shape != previous.shape or new[name].dtype != previous.dtype:
            raise ValueError(f"Changed layout for {name}")
    for name in (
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
        np.testing.assert_array_equal(new[name], old[name], err_msg=name)
    tokens, text, write = new["tokens"], new["positions"], new["writePositions"]
    length = tokens.shape[-1]
    if (
        tokens.ndim != 3
        or tokens.shape[:2] != (128, 3)
        or text.shape != (4,)
        or text.dtype.kind not in "iu"
        or not np.array_equal(text, np.arange(4) + text[0])
        or text[0] < 0
        or text[-1] >= length - 5
        or write.shape != (4,)
        or write.dtype.kind not in "iu"
        or not np.array_equal(write, np.arange(length - 5, length - 1))
    ):
        raise ValueError("Expected separate text slots and four pre-final write slots")
    np.testing.assert_array_equal(tokens[..., text], new["markers"][0])

    external = [k for k in old if k.startswith("external_")]
    if not external or new["loss"].shape != (2, 64):
        raise ValueError("Missing external comparator or training trace")
    for name in (*external, "loss"):
        # The internal loss may change at the first step with the new write slots.
        before, after = old[name], new[name]
        if name == "loss":
            before, after = before[1], after[1]
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            raise ValueError(f"Nonfinite external comparator {name}")
        np.testing.assert_allclose(after, before, atol=1e-5, rtol=1e-5, err_msg=name)
    for name in ("off", "text", "external"):
        arm = p.ARMS.index(name)
        np.testing.assert_array_equal(
            new["pred"][:, arm], old["pred"][:, arm], err_msg=name
        )


def report():
    d = io.load(p.DEST, PINS[8056])
    previous = io.load(p.base.file(8053, "policy"), PINS[8053])
    rows = []
    for j, model in enumerate(p.MODELS):
        old = io.load(p.base.file(8051 + j, model), PINS[8051 + j])
        new = io.load(p.file(8057 + j, model), PINS[8057 + j])
        matched(old, new)
        np.testing.assert_array_equal(old["pred"], previous["pred"][j])
        rows.append(prior.validate(new, d))
    result = {k: np.stack([row[k] for row in rows]) for k in prior.FIELDS}
    result["direct"] = previous["direct"]
    return {
        "run": 8059,
        "registration": p.REG,
        "sources": [PINS[n] for n in SOURCES],
        "arms": p.ARMS,
        "layout": "R8053 fields and direct tables. Move only the four internal writes to the positions immediately before the final token. Check text slots, inputs, external weights and losses, and all three control actions before scoring.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
