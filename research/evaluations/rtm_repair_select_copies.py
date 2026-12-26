"""R6116. One observed probe for all readers with public or hidden copies."""

import numpy as np
import rtm_repair_align_actions as prior
import rtm_repair_select_actions as source

plan = source.plan
data = source.data
PINS = plan.PINS
io = plan.io
DEST = data.file(6116, "select-copies")
POLICIES = (*prior.POLICIES, "all")


def execute(v, pairs, order):
    selected = v["selected"]
    observed = []
    for idx in np.ndindex(selected.shape):
        k = idx[-1]
        code = int(order[k, selected[idx]])
        observed.append(data.base.observe(pairs[k], code // 2, 4 + code % 2, 0))
    probe = np.array(observed).reshape(selected.shape)
    yes = probe == ""
    shape = v["p"].shape[:-1]
    base = prior.previous.policies(
        v,
        np.broadcast_to(selected[:, None], shape),
        np.broadcast_to(yes[:, None], shape),
        True,
    )[0]
    visible, sign = prior.decide(v, yes, False)
    hidden, missing = prior.decide(v, yes, True)
    if missing.any():
        raise ValueError("Unavailable evidence used")
    policies = np.stack(
        [base[:, :, 0], base[:, :, 3], visible, hidden, base[:, :, 1]], 2
    )
    trials = []
    for idx in np.ndindex(policies.shape):
        k, j = idx[-2:]
        code = int(order[k, j])
        trials.append(
            data.base.observe(pairs[k], code // 2, 2 + code % 2, int(not policies[idx]))
        )
    receipt, loc = prior.previous.prior.encode(trials, policies.shape)
    return {
        "probe": probe,
        "yes": yes,
        "orientation": sign,
        "choice": policies,
        "receipt": receipt,
        "index": loc,
        "exact": receipt[loc] == "",
    }


def public(v):
    return {
        **{k: v[k] for k in ("selected", "p", "q", "cards", "separate")},
        "off": v["prob"][:, 3],
    }


def report():
    v = public(source.frozen())
    return {
        "run": 6116,
        "registration": data.REG,
        "sources": [PINS[6110], PINS[6113]],
        "policies": POLICIES,
        "readers": plan.READERS,
        "layout": "Five policies with one common inspection per model, pattern and operation pair. No clean reference or hidden damage bit available to the update.",
    }, execute(v, data.tools(), data.schedule())


if __name__ == "__main__":
    io.save(DEST, *report())
