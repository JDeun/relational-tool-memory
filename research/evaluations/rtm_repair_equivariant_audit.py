"""R6522. Verify paired writes, inactive questions and restoration across four arms."""

import json

import numpy as np
import rtm_repair_equivariant_policy as policy
import rtm_repair_ordered_restore as prior

io = policy.io
PINS = policy.PINS
DEST = policy.data.file(6522, "audit")


def report():
    z = io.load(policy.sample.DEST, PINS[6516])
    v = io.load(policy.sample.source.previous.score.channel.DEST, PINS[6412])
    parts = v["part"][z["ids"]].sum(-1)
    topic = z["labels"][z["row"]]
    signed = np.where(topic == 0, parts[..., 0], -parts[..., 1])
    np.testing.assert_allclose(2 * z["target"] - 1, signed, rtol=0, atol=1e-12)
    rows = []
    for j, name in enumerate(policy.MODELS):
        path = policy.data.file(6517 + j, "apply-" + name)
        meta = json.loads(path.read_text())
        u = io.load(path, PINS[6517 + j])
        old = io.load(
            policy.routed.data.file(6467 + j, "apply-" + name), PINS[6467 + j]
        )
        np.testing.assert_array_equal(u["base_matrix"], old["matrix"])
        checks = []
        for label in policy.VERSIONS:
            arm = {
                k.removeprefix(label + "_"): v
                for k, v in u.items()
                if k.startswith(label + "_")
            }
            check = prior.audit(meta["details"][label], arm)
            lost = arm["ordinary_lostCount"]
            if lost[:, 1].any():
                raise ValueError("Inactive accuracy changed")
            checks.append({**check, "lost": lost})
        rows.append({k: np.stack([r[k] for r in checks]) for k in checks[0]})
    return {
        "run": 6522,
        "registration": policy.data.REG,
        "sources": [PINS[n] for n in (6412, 6467, 6468, 6516, 6517, 6518)],
        "versions": policy.VERSIONS,
        "layout": "R6455 checks by model, variant and seed. Baseline matrices checked exactly against R6467/68. Lost counts by baseline, inactive and forced condition. R6517/18 require exact hidden and logit restoration before saving.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
