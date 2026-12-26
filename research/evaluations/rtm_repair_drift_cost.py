"""R6545. Budget, realized verification counts and preregistered gates."""

import json

import numpy as np
import rtm_repair_drift_score as score

io = score.io
PINS = score.PINS
policy = score.policy
DEST = score.data.file(6545, "cost")


def report():
    z = io.load(score.stream.DEST, PINS[6535])
    u = io.load(policy.trust.DEST, PINS[6536])
    y = io.load(score.DEST, PINS[6540])
    replay = io.load(score.data.file(6542, "audit"), PINS[6542])
    verify = io.load(score.data.file(6543, "verify"), PINS[6543])
    if (
        verify["error"].max() > 1e-12
        or replay["error"].max() > 1e-12
        or (replay["check"][..., 0] != 24).any()
    ):
        raise ValueError("Unverified condition")
    cost = []
    for j, name in enumerate(policy.trust.MODELS):
        meta = json.loads(score.data.file(6537 + j, "apply-" + name).read_text())
        old = io.load(
            io.ROOT
            / f"rtm-autoresearch-{6517 + j}-prefix-repair-equivariant-apply-{name}.json",
            PINS[6517 + j],
        )
        ct = meta["cost"]
        if ct["internalParams"] != np.prod(old["joint_matrix"].shape[1:]):
            raise ValueError("Inconsistent learned matrix")
        cost.append(
            [
                ct[k]
                for k in (
                    "internalMAC",
                    "tanhMAC",
                    "linearMAC",
                    "probeMAC",
                    "internalParams",
                    "externalParams",
                    "probeParams",
                )
            ]
        )
    selected = np.stack([u["selected"], u["random_selected"]], 1)
    checked = selected[..., None] == np.arange(2)
    by_source = checked.sum(-2)
    np.testing.assert_array_equal(by_source.sum(-1), np.full(by_source.shape[:-1], 360))
    np.testing.assert_array_equal(
        checked.any(-1), np.broadcast_to(z["offered"], selected.shape)
    )
    found = (checked * z["damage"]).sum(-2)
    r = y["rate"]
    strong = r[:, :, 0, 0, 2]
    first = strong - r[:, :, 1, 0, 2] >= 0.005 - 1e-12
    other = strong[:, :, None] - r[:, :, 2:, 0, 2] >= 0.001 - 1e-12
    stable = r[:, :, 0, 0, 0] >= r[:, :, 1, 0, 0] - 0.001 - 1e-12
    candidate = first.all() and other[:, :, :2].all() and stable.all()
    select = other[:, :, 2].all()
    gain = strong[..., None] - y["baseline"][:, :, 2]
    passed = (gain >= np.array([0.03, 0.01, 0.01]) - 1e-12).all()
    accept = np.array([candidate, select, passed], bool)
    np.testing.assert_array_equal(accept, [y["candidate"], y["select"], y["adopt"]])
    return {
        "run": 6545,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [
            PINS[i] for i in (6517, 6518, 6535, 6536, 6537, 6538, 6540, 6542, 6543)
        ],
        "layout": "Cost columns as R6523. Counts by model, value or random, scenario, population, path and source. Accept for updating trust, choosing source and unique gain under strong reversal. Counts and MACs do not represent latency.",
    }, {"cost": np.array(cost), "checks": by_source, "found": found, "accept": accept}


if __name__ == "__main__":
    io.save(DEST, *report())
