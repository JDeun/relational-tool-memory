"""R6356. Flip one actual history observation, then reinstate and rescore it."""

import json

import numpy as np
import rtm_repair_dual_verify as verify

score = verify.score
data = score.data
io = score.io
policy = score.policy
PINS = score.PINS
DEST = data.file(6356, "audit")


def report():
    a = io.load(data.DEST, PINS[6347])
    p = io.load(policy.DEST, PINS[6352])
    s = io.load(score.DEST, PINS[6354])
    laws = io.load(policy.previous.ex.dev.DEST, PINS[6311])["law"]
    b = io.load(policy.previous.probe.policy.scope.previous.train.DEST, PINS[6274])
    test = b["test"].copy()
    powers = 2 ** np.arange(5, -1, -1)
    pristine = test @ powers
    edited = test.copy()
    edited[:, -1] ^= 1
    damaged = edited @ powers
    np.testing.assert_array_equal(damaged, pristine ^ 1)
    edited[:, -1] = test[:, -1]
    restored = edited @ powers
    np.testing.assert_array_equal(pristine, restored)
    scores = []
    for index in (pristine, damaged, restored):
        choice = (p["scores"][..., index] < 0).astype(np.int8)
        scores.append(
            np.stack(
                [
                    verify.success(
                        choice, s["topic"], a["cases"], law, s["rates"]
                    ).mean((-1, -2))
                    for law in laws
                ],
                -1,
            )
        )
    np.testing.assert_array_equal(scores[0], scores[2])
    np.testing.assert_allclose(scores[0].mean(-1), s["mean"], rtol=0, atol=1e-12)
    flips = []
    residual = []
    for i, name in enumerate(policy.NAMES):
        raw, u = policy.models(i, name)
        path = data.file(6350 + i, "apply-" + name)
        meta = json.loads(path.read_text())
        dim = raw["mlpInput"].shape[-1]
        if u["matrix"].shape != (2, 12, dim):
            raise ValueError("Parameter count")
        for j, detail in enumerate(meta["details"]):
            h = detail["history"]
            snapshots = u["snapshot"][j]
            if snapshots.shape != (48, 4, dim) or h != (3, 60)[j]:
                raise ValueError("Unexpected sample")
            x = (u["features"] / u["scale"]).clip(-3, 3)
            trust = b["probability"][j, 0, h]
            signed = (
                x[:, None, :, :]
                * u["link"][..., None]
                * np.array([trust, 1 - trust])[:, None]
            )
            delta = signed.reshape(48, 4, 12) @ u["matrix"][j]
            delta /= np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1)
            np.testing.assert_allclose(delta, snapshots, rtol=0, atol=3e-6)
        flips.append(u["ordinary_flipCount"])
        residual.append(u["ordinary_maxLogit"])
    return {
        "run": 6356,
        "registration": data.REG,
        "sources": [
            PINS[k] for k in (6274, 6311, 6347, 6348, 6349, 6350, 6351, 6352, 6354)
        ],
        "layout": "Scores for pristine, wrong final history bit and restored bit by model, seed, policy and environment. Ordinary columns are reference, bypass and forced. Same cached grid for all histories.",
    }, {
        "index": np.stack([pristine, damaged, restored]),
        "score": np.stack(scores),
        "flips": np.stack(flips),
        "ordinaryError": np.stack(residual),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
