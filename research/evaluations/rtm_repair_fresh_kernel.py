"""R6228. Conditional rewards and common direction transitions for each tool."""

import numpy as np
import rtm_repair_fresh_actions as actions
import rtm_repair_switch_kernel as process

data = actions.data
policy = actions.policy
io = data.io
PINS = data.PINS
DEST = data.file(6228, "fresh-kernel")
GRID = np.arange(129) / 128
HAZARDS = (0.02, 0.02 / 3)


def condition(tool, z, w):
    # Reuse the native probe and final repair receipts, never the actual fault.
    seen = z["probe"][tool, :, None] != np.arange(2)
    fail = ~z["success"][tool]
    paid = fail[np.arange(2)[:, None], seen.astype(int)]
    err = w.sum(2) @ fail
    loss = np.einsum("nij,ij->n", w, paid)
    one = np.einsum("nij,ij->n", w, seen)
    mass = w.sum((1, 2))
    return np.column_stack([err, loss]), np.stack([mass, mass - one, one])


def build(z, x, pre):
    k = np.empty((2, 3, 2, 2, 129, 129))
    r = np.empty((3, 2, 2, 129, 2, 2, len(policy.READERS)))
    for tool in range(3):
        select = z[pre + "_tool"] == tool
        w = z[pre + "_w"][select]
        raw = x[pre + "_choice"][..., select]
        transitions = [
            process.transfers(GRID, x[pre + "_p"][select], h) for h in HAZARDS
        ]
        for d in (0, 1):
            events = condition(tool, z, w[:, ::-1] if d else w)
            loss = events[0]
            # Unassisted decision depends on the sign of the belief, not its magnitude.
            failure = loss[:, 0].sum() + raw @ (loss[:, 1] - loss[:, 0])
            idx = np.sign(np.arange(129) - 64) + 1
            r[tool, d, 0] = np.moveaxis(failure[..., idx], -1, 0)
            r[tool, d, 1] = loss[:, 2].sum() + 0.04
            for pay in (0, 1):
                acts = np.full((len(w), 129), 2 * pay, np.uint8)
                for h, tr in enumerate(transitions):
                    k[h, tool, d, pay] = process.transition(acts, GRID, events, tr)[0]
    np.testing.assert_allclose(r[:, :, 1], 0.14, atol=1e-12, rtol=0)
    if not ((r >= -1e-12) & (r <= 1 + 1e-12)).all():
        raise ValueError("Unexpected costs")
    return k, r


def report():
    x = io.load(policy.DEST, PINS[6226])
    z = io.load(actions.DEST, PINS[6227])
    out = {}
    for pre in data.COHORTS:
        out[pre + "_kernel"], out[pre + "_cost"] = build(z, x, pre)
    return {
        "run": 6228,
        "registration": data.REG,
        "sources": [PINS[6226], PINS[6227]],
        "hazards": HAZARDS,
        "layout": "Kernel by hazard, tool, direction, purchase, prior, next state. Cost by tool, direction, purchase, prior, seed, model and reader. Purchase includes its charge.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
