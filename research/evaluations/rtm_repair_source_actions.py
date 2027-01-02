"""R6102. Execute one inspection and compare updates with matched information."""

import numpy as np
import rtm_repair_shared_actions as prior
import rtm_repair_source_plan as plan

fresh = plan.fresh
PINS = plan.PINS
io = plan.io
DEST = fresh.file(6102, "source-actions")


def policies(v, selected, yes, restricted):
    choice, w, rev = prior.propagate(
        v["p"][:, :, None], v["q"][:, :, None], selected[:, :, None], yes[:, :, None]
    )
    results = choice[:, :, 0]
    if restricted:
        item, hard, _ = np.moveaxis(results, 2, 0)
        separate = v["separate"][:, None, :]
        if (separate & (selected[..., None] == np.arange(4))).any():
            raise ValueError("Expected an inspection of the shared source")
        common = np.where(separate, item, hard)
        fallback = np.where(separate, v["off"][:, None, None] >= 0.5, hard)
        results = np.stack([item, hard, common, fallback], 2)
    return results, w[:, :, 0], rev[:, :, 0]


def run(v, restricted, pairs, order):
    selected = v["selected" if restricted else "unrestricted"]
    receipts = []
    for idx in np.ndindex(selected.shape):
        k = idx[-1]
        code = int(order[k, selected[idx]])
        receipts.append(fresh.base.observe(pairs[k], code // 2, 4 + code % 2, 0))
    probe, ix = prior.encode(receipts, selected.shape)
    choose, w, rev = policies(v, selected, probe[ix] == "", restricted)
    trials = []
    for idx in np.ndindex(choose.shape):
        k, t = idx[-2:]
        code = int(order[k, t])
        trials.append(
            fresh.base.observe(pairs[k], code // 2, 2 + code % 2, int(not choose[idx]))
        )
    result, loc = prior.encode(trials, choose.shape)
    return {
        "probe": probe,
        "probeIndex": ix,
        "choice": choose,
        "reverse": rev,
        "weight": w,
        "receipt": result,
        "index": loc,
        "exact": result[loc] == "",
    }


def report():
    v = io.load(plan.DEST, PINS[6099])
    for k, val in plan.report()[1].items():
        np.testing.assert_array_equal(v[k], val)
    v = {key: v[key] for key in ("p", "q", "separate", "selected", "unrestricted")}
    v["off"] = io.load(plan.DEST, PINS[6099])["prob"][:, 3]
    args = fresh.tools(), fresh.schedule()
    shared = run(v, True, *args)
    free = run(v, False, *args)
    return {
        "run": 6102,
        "registration": fresh.REG,
        "sources": [PINS[6096], PINS[6099]],
        "readers": plan.READERS,
        "policies": plan.POLICIES,
        "freePolicies": plan.prior.POLICIES,
        "layout": "One actual inspection per model, reader, source pattern and function pair. Shared receipts within each update comparison. Free uses a separate unrestricted inspection, never combined with the first.",
    }, {**shared, **{"free_" + k: a for k, a in free.items()}}


if __name__ == "__main__":
    io.save(DEST, *report())
