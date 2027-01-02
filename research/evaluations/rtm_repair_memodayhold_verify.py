"""R8397. Independent SQL-free recount and preregistered replication checks."""

import numpy as np
import rtm_repair_memodayhold_data as data
from rtm_repair_memodayhold_recount import recount
from rtm_repair_memodaypair_data import read as original


def execution(raw, prior, choices):
    np.testing.assert_array_equal(raw["tokens"], prior["tokens"])
    np.testing.assert_array_equal(raw["logits"].argmax(-1), choices[..., :3])
    expected = raw["logits"].reshape(-1, 3, 4)[raw["liveRows"]]
    if expected.shape != (120, 3, 4) or (raw["norm"] <= 0).any():
        raise ValueError("Missing full-model edits")
    live = np.abs(expected[:, :2] - raw["live"]).max(axis=(0, 2))
    restored = np.abs(expected[:, 0] - raw["restore"]).max()
    changed = np.sum(raw["stale"].argmax(-1) != raw["restore"].argmax(-1))
    general = raw["control"]
    if general.shape != (120, 4):
        raise ValueError("Missing general controls")
    return np.array(
        [
            *live,
            restored,
            general[:, 0].max(),
            changed,
            general[:, 1].mean(),
            (general[:, 2] != general[:, 3]).sum(),
        ]
    )


def report():
    public, policy, score = map(data.read, (8392, 8395, 8396))
    counted = recount(public, policy, score)
    delta = counted["delta"]
    lower = counted["interval"][..., 0]
    checks = np.stack(
        [
            execution(data.read(8393 + i), original(8384 + i), policy["choices"][i])
            for i in range(2)
        ]
    )
    valid = (checks[:, :4] <= 0.003).all(-1)
    if not valid.all():
        raise ValueError("Live pass, correction or disabled control drift")
    overall = (delta[..., 0] >= 0.02) & (lower[..., 0] > 0)
    recovery = (delta[..., 1] >= 0.1) & (lower[..., 1] > 0) & (lower[..., 2] >= -0.02)
    preserved = lower[..., 3] >= -0.005
    passed = overall & recovery & preserved & valid[:, None]
    advantage = (delta[..., 4] >= 0.02) & (lower[..., 4] > 0) & valid[:, None]
    decisions = score["decisions"]
    changed = (decisions[:, 0] != decisions[:, 1]).sum(axis=(1, 2, 3))
    return {
        "run": 8397,
        "registration": data.REG,
        "sources": [data.PINS[i] for i in (8384, 8385, *range(8392, 8397))],
        "lock": "bff2ec8548e0daa4ea285c163cb6e1bccc39dd8c",
        "layout": "Guarded then plain two-receipt readers. Checks as R8382. Passed requires overall gain, recovery of revoked exceptions, retained exception protection, and the registered overall floor versus plain. Advantage separately compares with the best direct predictor.",
    }, {
        **counted,
        "checks": checks,
        "passed": passed,
        "advantage": advantage,
        "changed": changed,
        "overall": overall,
        "recovery": recovery,
        "preserved": preserved,
    }


if __name__ == "__main__":
    data.io.save(data.file(8397, "verify"), *report())
