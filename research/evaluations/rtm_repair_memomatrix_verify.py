"""R8382. Independently check the information bound, matched SQL grades and writes."""

import numpy as np
import rtm_repair_memomatrix_data as data
from rtm_repair_memomatrix_bound import bound
from rtm_repair_memomatrix_recount import recount


def execution(raw, decisions):
    outputs = raw["logits"]
    np.testing.assert_array_equal(outputs[:, 0, 0], outputs[:, 1, 0])
    np.testing.assert_array_equal(outputs.argmax(-1), decisions[..., :7, :].argmax(-1))
    if raw["params"][0] != raw["params"][1] or (raw["norm"] <= 0).any():
        raise ValueError("Unequal adapter sizes or empty writes")
    expected = outputs.reshape(-1, 7, 4)[raw["liveRows"]]
    if expected.shape != (120, 7, 4):
        raise ValueError("Missing full passes")
    errors = np.abs(expected[:, :2] - raw["live"]).max(axis=(0, 2))
    restore = np.abs(expected[:, 0] - raw["restore"]).max()
    stale = np.sum(raw["stale"].argmax(-1) != raw["restore"].argmax(-1))
    ordinary = raw["control"]
    if ordinary.shape != (120, 4):
        raise ValueError("Missing controls")
    return np.array(
        [
            *errors,
            restore,
            ordinary[:, 0].max(),
            stale,
            ordinary[:, 1].mean(),
            (ordinary[:, 2] != ordinary[:, 3]).sum(),
        ]
    )


def report():
    public, policy, score = map(data.read, (8377, 8380, 8381))
    audited = bound(public, policy)
    counted = recount(public, policy, score)
    checks = np.stack(
        [execution(data.read(8378 + i), policy["p"][i]) for i in range(2)]
    )
    if (checks[:, :4] > 0.003).any():
        raise ValueError("Live, correction or disabled output drift")
    return {
        "run": 8382,
        "registration": data.REG,
        "sources": [data.PINS[i] for i in range(8377, 8382)],
        "lock": "7335687899a759c9f32f98caff5f04ba86580667",
        "layout": "Integer enumeration of 32 hypotheses. Stage order adaptive, fixed, prior. Expected accuracy conditional on profiles, separate from observed counts. Checks per model are maximum internal and external live error, stale correction error, disabled drift, changed stale decisions, forced KL and forced changes on ordinary prompts.",
    }, {
        **audited,
        **counted,
        "checks": checks,
        "passed": score["internal"] & (checks[:, :4] <= 0.003).all(-1),
    }


if __name__ == "__main__":
    data.io.save(data.file(8382, "verify"), *report())
