"""R6559. Recompute every action from clean histories, and verify the gates."""

import json

import numpy as np
import rtm_repair_drift_compare as compare
import rtm_repair_ordered_restore as restore
from test_repair_drift_reward import reference

score = compare.score
io = score.io
PINS = score.PINS
DEST = score.data.file(6559, "validate")


def report():
    y = io.load(score.DEST, PINS[6540])
    z = io.load(score.stream.DEST, PINS[6535])
    a = io.load(score.data.DEST, PINS[6532])
    main = io.load(score.data.file(6549, "alternative"), PINS[6549])["choice"]
    other = io.load(compare.ablate.DEST, PINS[6555])["choice"]
    result = io.load(compare.DEST, PINS[6556])
    src = score.stream.mass
    mass = io.load(src.DEST, PINS[6441])
    tools = io.load(src.previous.score.prior.DEST, PINS[6402])
    choice = np.concatenate([main, other], 2)
    merged = choice.reshape(*choice.shape[:2], -1, *choice.shape[4:])
    alt = reference(
        merged,
        z["ticket"],
        y["topic"],
        a["family"],
        tools["point"],
        mass["cases"],
        z["clean"],
    )
    alt = alt.reshape(result["path"].shape)
    error = abs(alt - result["path"])
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    scores = alt.mean(-1)
    rates = scores[:, :, :, 0]
    strong = rates[:, :, :, 2]
    both = strong[:, :, 0]

    def unique(index):
        r = scores[:, :, index, :, 2]
        return all(
            (r[:, :, 0] - v >= limit - 1e-12).all()
            for v, limit in [
                (r[:, :, 1], 0.03),
                (r[:, :, 2:31].max(2), 0.01),
                (r[:, :, 31:].max(2), 0.01),
            ]
        )

    accept = np.array(
        [
            (both[:, :, None] - strong[:, :, 1:3] >= 0.001 - 1e-12).all(),
            (both - strong[:, :, 3] >= 0.001 - 1e-12).all(),
            (strong[:, :, 3] - both >= 0.001 - 1e-12).all()
            and (rates[:, :, 3] - rates[:, :, 0] >= -0.001 - 1e-12).all(),
            unique(0),
            unique(3),
        ]
    )
    np.testing.assert_array_equal(accept, result["accept"])
    rows = []
    for m, name in enumerate(score.policy.trust.MODELS):
        path = score.data.file(6553 + m, "apply-" + name)
        w = io.load(path, PINS[6553 + m])
        check = restore.audit(json.loads(path.read_text())["details"], w)
        rows.append({**check, "lost": w["ordinary_lostCount"]})
    return {
        "run": 6559,
        "registration": compare.ablate.channels.REG,
        "freeze": compare.FREEZE,
        "sources": [
            PINS[i]
            for i in (6402, 6441, 6532, 6535, 6540, 6549, 6553, 6554, 6555, 6556)
        ],
        "layout": "Independent per-path errors. Common replay checks use relation-first samples and original restoration controls. See R6562 for individual live-path and restoration checks for each intervention.",
    }, {
        "error": error,
        "accept": accept,
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
