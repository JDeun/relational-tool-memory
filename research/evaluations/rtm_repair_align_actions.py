"""R6107. Matched inspection replay with visible or unidentifiable records."""

import numpy as np
import rtm_repair_align_plan as plan
import rtm_repair_source_actions as previous

io = plan.io
PINS = plan.PINS
fresh = plan.fresh
DEST = fresh.file(6107, "align-actions")
POLICIES = ("item", "bySource", "visible", "hidden")


def decide(v, yes, hide):
    p, q = v["p"], v["q"]
    idx = v["selected"]
    cards = v["cards"]
    if hide:
        cards = np.full_like(cards, "")
    signs = np.stack(
        [
            plan.orientation(cards.reshape(-1, 4, 2), i.ravel()).reshape(*i.shape, 4)
            for i in idx
        ]
    )
    pick = idx[:, None, ..., None]
    y = yes[:, None, ..., None]
    pa, pb = (np.take_along_axis(x, pick, -1) for x in (p, q))
    flip = np.where(y, pb > pa, 1 - pb > 1 - pa)
    # Align each copy to the checked one before using its own opposite score.
    same = signs[:, None] == 1
    reverse = signs[:, None] == -1
    swap = (flip & same) | (~flip & reverse)
    separate = v["separate"][:, None, :]
    off = v["off"][:, None, None] >= 0.5
    checked = pick == np.arange(4)
    if (checked & separate).any():
        raise ValueError("Wrong inspection source")
    result = np.where(separate, off, np.where(swap, q, p) >= 0.5)
    return np.where(checked, y, result), signs


def report():
    v = io.load(plan.DEST, PINS[6106])
    raw = io.load(previous.DEST, PINS[6102])
    # Replay only the joint reader's receipt even for the external controls.
    yes = raw["probe"][raw["probeIndex"][:, 0]] == ""
    shape = v["p"].shape[:-1]
    base = previous.policies(
        v,
        np.broadcast_to(v["selected"][:, None], shape),
        np.broadcast_to(yes[:, None], shape),
        True,
    )[0]
    visible, orientation = decide(v, yes, False)
    hidden, missing = decide(v, yes, True)
    policies = np.stack([base[:, :, 0], base[:, :, 3], visible, hidden], 2)
    np.testing.assert_array_equal(policies[:, 0, :2], raw["choice"][:, 0, [0, 3]])
    if missing.any():
        raise ValueError("Invisible link recovered")
    pairs = fresh.tools()
    order = fresh.schedule()
    receipts = []
    for index in np.ndindex(policies.shape):
        k, j = index[-2:]
        code = int(order[k, j])
        receipts.append(
            fresh.base.observe(
                pairs[k], code // 2, 2 + code % 2, int(not policies[index])
            )
        )
    receipt, loc = previous.prior.encode(receipts, policies.shape)
    return {
        "run": 6107,
        "registration": plan.REG,
        "sources": [PINS[6106], PINS[6102]],
        "readers": plan.previous.READERS,
        "policies": POLICIES,
        "layout": "Same single logged joint inspection across all four policies and all five readers. Only the field replacements are executed anew.",
    }, {
        "yes": yes,
        "orientation": orientation,
        "choice": policies,
        "receipt": receipt,
        "index": loc,
        "exact": receipt[loc] == "",
    }


if __name__ == "__main__":
    io.save(DEST, *report())
