"""R6093. Run a single probe then repair one or all related decisions."""

import numpy as np
import rtm_repair_shared_plan as plan

data = plan.data
PINS = plan.PINS
io = plan.io
DEST = data.file(6093, "shared-actions")


def propagate(p, q, index, first):
    if p.shape != q.shape or p.shape[:-1] != index.shape or first.shape != index.shape:
        raise ValueError("Invalid group shapes")
    # Use only the outcome of the probe. No access to pattern or target labels.
    ps, qs = (np.take_along_axis(x, index[..., None], -1) for x in (p, q))
    e, f = (np.where(first[..., None], x, 1 - x) for x in (ps, qs))
    weight = np.divide(f, e + f, out=np.full_like(f, 0.5), where=e + f > 0)
    hard = np.where(f > e, q, p)
    soft = (1 - weight) * p + weight * q
    merged = np.stack([p, hard, soft], axis=3)
    use = index[..., None] == np.arange(4)
    decision = np.where(use, first[..., None], p >= 0.5)
    choices = np.where(
        use[:, :, :, None], first[:, :, :, None, ..., None], merged >= 0.5
    )
    np.testing.assert_array_equal(choices[:, :, :, 0], decision)
    return choices, weight[..., 0], (f > e)[..., 0]


def encode(receipts, shape):
    text, ix = np.unique(receipts, return_inverse=True)
    return text, ix.reshape(shape)


def report():
    v = io.load(plan.DEST, PINS[6092])
    for k, val in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], val)
    pair = data.tools()[12:]
    order = data.schedule()[12:]
    selected = v["selected"]
    receipts = []
    for idx in np.ndindex(selected.shape):
        k = idx[-1]
        code = int(order[k, selected[idx]])
        receipts.append(data.observe(pair[k], code // 2, 4 + code % 2, 0))
    probe, ix = encode(receipts, selected.shape)
    yes = probe[ix] == ""
    p, q = [
        np.broadcast_to(v[key][:, :, None], (*selected.shape, 4)) for key in ("p", "q")
    ]
    choose, weight, reverse = propagate(p, q, selected, yes)
    trials = []
    for idx in np.ndindex(choose.shape):
        k, t = idx[-2:]
        code = int(order[k, t])
        trials.append(
            data.observe(pair[k], code // 2, 2 + code % 2, int(not choose[idx]))
        )
    result, loc = encode(trials, choose.shape)
    return {
        "run": 6093,
        "registration": plan.REG,
        "sources": [PINS[6079], PINS[6092]],
        "readers": plan.READERS,
        "selectors": plan.RULES,
        "policies": plan.POLICIES,
        "layout": "First-field choices. Probe outcomes are shared by three update policies. Receipts by text dictionary and index. Empty means success.",
    }, {
        "probe": probe,
        "probeIndex": ix,
        "choice": choose,
        "weight": weight,
        "reverse": reverse,
        "receipt": result,
        "index": loc,
        "exact": result[loc] == "",
    }


if __name__ == "__main__":
    io.save(DEST, *report())
