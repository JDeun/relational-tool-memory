"""R8388. Two-step evidence, observed and conditional-on-history accuracy."""

import numpy as np
import rtm_repair_memodaypair_data as data
from rtm_repair_memodaypair_bound import bound
from rtm_repair_memodaypair_recount import recount


def execution(raw, decisions):
    output = raw["logits"]
    np.testing.assert_array_equal(output.argmax(-1), decisions[..., :7, :].argmax(-1))
    if raw["params"][0] != raw["params"][1] or (raw["norm"] <= 0).any():
        raise ValueError("Unequal adapter sizes or empty writes")
    # A missing response leaves the recurrent state and provider weights intact.
    trace = raw["trace"]
    for start in range(1, 5):
        branch = trace[:, start]
        np.testing.assert_array_equal(branch[:, :, 5:17], branch[:, :, 18:30])
        for reply in range(4):
            both = trace[:, 5 + 4 * (start - 1) + reply]
            np.testing.assert_allclose(
                both[:, :, :17], branch[:, :, :17], atol=1e-5, rtol=0
            )
    expected = output.reshape(-1, 7, 4)[raw["liveRows"]]
    if expected.shape != (120, 7, 4):
        raise ValueError("Missing full passes")
    error = np.abs(expected[:, :2] - raw["live"]).max(axis=(0, 2))
    restored = np.abs(expected[:, 0] - raw["restore"]).max()
    changed = np.sum(raw["stale"].argmax(-1) != raw["restore"].argmax(-1))
    general = raw["control"]
    if general.shape != (120, 4):
        raise ValueError("Missing general controls")
    return np.array(
        [
            *error,
            restored,
            general[:, 0].max(),
            changed,
            general[:, 1].mean(),
            (general[:, 2] != general[:, 3]).sum(),
        ]
    )


def report():
    public, policy, score = map(data.read, (8383, 8386, 8387))
    audited = bound(public, policy)
    counted = recount(public, policy, score)
    checks = np.stack(
        [execution(data.read(8384 + i), policy["p"][i]) for i in range(2)]
    )
    valid = (checks[:, :4] <= 0.003).all(-1)
    if not valid.all():
        raise ValueError("Live pass, correction or disabled control drift")
    outcomes = np.stack(
        [score[name] & valid for name in ("improved", "selective", "internal")], 1
    )
    return {
        "run": 8388,
        "registration": data.REG,
        "sources": [data.PINS[i] for i in range(8383, 8388)],
        "lock": "e8cbfb3b058bf6635db7c0d1562218e5b3f62103",
        "layout": "Independent 32-world calculation and SQL grade checks. Stages two, one, zero. Checks as R8382. Passed columns are second lookup lift, selective recovery and internal advantage. Unseen gives stable exceptional target mass with first or both probes nonexceptional.",
    }, {**audited, **counted, "checks": checks, "passed": outcomes}


if __name__ == "__main__":
    data.io.save(data.file(8388, "verify"), *report())
