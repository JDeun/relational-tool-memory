"""Open the selected diagnostic and only its realized follow-up branch."""

import numpy as np
from rtm_repair_memodispute_score import submit
from rtm_repair_memopair_observe import ask


def observe(source, v, rows, choice, follow, caller=submit):
    """Collect two binary replies and masks in the original display order."""
    rows, choice, follow = map(np.asarray, (rows, choice, follow))
    bits = np.asarray(v["bits"])
    if (
        rows.shape != (128,)
        or rows.dtype.kind not in "iu"
        or (rows < 0).any()
        or any(
            (rows >= len(source[key])).any() for key in ("kind", "transport", "lane")
        )
    ):
        raise ValueError("Invalid source indices")
    for state, shape in ((choice, (128,)), (follow, (128, 2))):
        if (
            state.shape != shape
            or state.dtype.kind not in "iu"
            or ((state < 0) | (state > 7)).any()
        ):
            raise ValueError("Expected canonical state indices from zero to seven")
    if (follow == choice[:, None]).any():
        raise ValueError("Both follow-up branches must differ from the first state")
    if (
        bits.shape != (256, 8, 5)
        or bits.dtype.kind not in "biu"
        or not np.isin(bits[128:], (0, 1)).all()
    ):
        raise ValueError("Invalid evaluation receipts")
    bits = bits[128:]
    a, b, c, d, q = np.moveaxis(bits, -1, 0)
    states = 4 * q + 2 * (a ^ b) + (c ^ d)
    if not (np.sort(states, axis=1) == np.arange(8)).all():
        raise ValueError("Each request must present every state once")

    reply, keep = ask(source, rows, bits, choice, caller=caller)
    selected = follow[np.arange(128), reply]
    second, other = ask(source, rows, bits, selected, caller=caller)
    return {"reply": reply, "second": second, "keep": keep, "remain": keep & other}
