"""R8209. Require source evidence to exceed an estimated retrieval advantage."""

import numpy as np
import rtm_repair_memoagreecheck_data as p
import rtm_repair_memoauditroute_policy as old
from rtm_repair_memogapcheck_features import features

REG = "b6c99647eeb232ddaa28ebc567669a55684d996c"
io, PINS = p.io, p.PINS
STRATEGIES = ("gap", "filter", "abstain", "trust", "recent")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memogapcheck-{label}.json"


DEST = file(8209, "policy")


def route(audit, order, beta, gap):
    estimated, orig = old.filter_source(audit)
    prob = estimated.repeat(8)
    evidence = np.log(prob / (1 - prob))
    allow = abs(evidence) > beta * gap[order] + 1e-12
    path = np.where(allow, np.where(evidence > 0, 1, 2), 0)
    rest = orig.reshape(-1, 5).repeat(8, axis=0)
    return np.column_stack((path, rest[:, [0, 2, 1, 4]]))


def controls(a, d, x):
    # The no-evidence internal path is always the unchecked nearest case.
    tmp = a.copy()
    tmp[..., 6] = tmp[..., 7]
    return old.table(tmp, old.before(d, x))


def public(d, group, h, models):
    stats = [
        features(x["emb"], d["bits"], d["train"], group, h["choice"][i])
        for i, x in enumerate(models)
    ]
    table = np.stack([controls(h["actions"][i], d, x) for i, x in enumerate(models)])
    observations = [old.world(s, seed=820901)[:2] for s in (0, 1)]
    gates = np.stack(
        [
            np.stack([route(u, o, y["beta"], y["gap"]) for y in stats])
            for u, o in observations
        ]
    )
    return dict(
        actions=table,
        gate=gates,
        audit=np.stack([x[0] for x in observations]),
        order=np.stack([x[1] for x in observations]),
        **{k: np.stack([y[k] for y in stats]) for k in stats[0]},
    )


def report():
    d = io.load(p.DEST, PINS[8203])
    group = io.load(p.old.old.DEST, PINS[8167])["group"][:128]
    h = io.load(p.file(8206, "policy"), PINS[8206])
    models = [
        io.load(p.file(8204 + i, name), PINS[8204 + i])
        for i, name in enumerate(p.MODELS)
    ]
    return {
        "run": 8209,
        "registration": REG,
        "sources": [PINS[n] for n in (8167, 8203, 8204, 8205, 8206)],
        "strategies": STRATEGIES,
        "readers": old.READERS,
        "seeds": [820901, 820902],
        "layout": "Calibrate scale on training families only. Decisions have no access to current replies. Share the same evidence threshold with every direct method.",
    }, public(d, group, h, models)


if __name__ == "__main__":
    io.save(DEST, *report())
