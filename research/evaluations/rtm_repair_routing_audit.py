"""R6474. Audit cross-fitting and replay on both matrix versions."""

import json

import numpy as np
import rtm_repair_ordered_restore as prior
import rtm_repair_routing_policy as policy
import rtm_repair_routing_probe as probe

io = policy.io
PINS = policy.PINS
DEST = policy.data.file(6474, "audit")


def isolated(x, y, family, pred):
    delta = []
    for f in np.unique(family):
        held = family == f
        flipped = y.copy()
        flipped[held] *= -1
        changed = probe.crossfit(x, flipped, family)
        delta.append(abs(changed[held] - pred[held]).max())
    return np.array(delta)


def report():
    z = io.load(policy.sample.DEST, PINS[6466])
    frozen = io.load(probe.DEST, PINS[6465])
    y = 1.0 - 2 * z["labels"]
    rows = []
    for j, name in enumerate(policy.MODELS):
        path = policy.data.file(6467 + j, "apply-" + name)
        meta = json.loads(path.read_text())
        u = io.load(path, PINS[6467 + j])
        fresh = prior.audit(meta["details"], u)
        old = prior.audit(
            meta["original"], {k[4:]: v for k, v in u.items() if k.startswith("old_")}
        )
        x = probe.dev_design(j, name)
        pred = frozen["train_" + name]
        check = isolated(x, y, frozen["family"], pred)
        new = io.load(policy.data.file(6463 + j, name), PINS[6463 + j])
        ref = probe.predict(probe.design(new, False), frozen["coef_" + name])
        np.testing.assert_allclose(ref, u["gate"], atol=1e-11, rtol=0)
        np.testing.assert_allclose(check, 0, atol=1e-12, rtol=0)
        rows.append(
            {
                "isolation": check,
                "trainingHits": np.array((0.5 + 0.5 * y * np.sign(pred)).sum()),
                **{k: np.stack([fresh[k], old[k]]) for k in fresh},
            }
        )
    return {
        "run": 6474,
        "registration": policy.data.REG,
        "sources": [
            PINS[k]
            for k in (6294, 6295, 6429, 6430, 6463, 6464, 6465, 6466, 6467, 6468)
        ],
        "layout": "Isolation by model, excluded tool. Reversal and inactive audits by model, new or old adapter and seed, in R6455 layout. A restored run was required to reproduce the original hidden and logit tensors before it could be saved.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
