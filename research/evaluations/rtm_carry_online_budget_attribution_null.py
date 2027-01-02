"""Numerical sensitivity check for the four exactly constant R3680 controls."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_replication_attribution as study
import torch

ROOT = study.seal.panels.ROOT
PATH = ROOT / "rtm-autoresearch-3680-replication-attribution.json"
LOCK = "d1026c40333b1b5fafd0ae32bd2212613a93a681ecf7c6926060a567f4fafcb3"


def verify():
    assert study.seal.sha(PATH) == LOCK
    ref = json.loads(PATH.read_text())
    labels = [
        f"{env}/{schedule}/{key}"
        for env in ("usual", "shifted")
        for schedule in study.seal.SCHEDULES
        for key in study.LABELS
    ]
    assert study.LABELS == (
        "internal",
        "direct",
        "relationOff",
        "overDirect",
        "overRelationOff",
    )
    assert set(labels) == set(ref["tests"]) and len(labels) == 20
    sim = study.trial.joint.simultaneous
    original = sim.simultaneous
    outputs = []

    def inspect(mu, draws):
        # An exact zero has no sampling variation. The fifth coordinate
        # duplicates the first once the third is set to zero.
        x = draws.reshape(20000, 4, 5)
        zero = float(max(abs(x[:, :, 2]).max(), abs(mu[2::5]).max()))
        assert zero < 1e-15
        np.testing.assert_allclose(x[:, :, 0], x[:, :, 4], rtol=0, atol=1e-15)
        np.testing.assert_allclose(mu[::5], mu[4::5], rtol=0, atol=1e-15)
        keep = np.arange(20) % 5
        take = np.isin(keep, [0, 1, 3])
        scale = draws[:, take].std(0, ddof=1)
        assert scale.min() > 1e-15
        mx = ((draws[:, take] - mu[take]) / scale).max(axis=1)
        q = float(np.quantile(mx, 0.95))
        lower = mu[take] - q * scale
        full = np.zeros(20)
        full[take] = lower
        full[4::5] = full[::5]
        outputs.append(
            {
                "source": LOCK,
                "critical": q,
                "maxZeroResidual": zero,
                "positive": int((full > 0).sum()),
                "pass": bool((full.reshape(4, 5)[:, [0, 3, 4]] > 0).all()),
                "lower": dict(zip(labels, full.tolist(), strict=True)),
            }
        )
        return original(mu, draws)

    with patch.object(sim, "simultaneous", inspect):
        replay = study.report()
    assert len(outputs) == 1 and json.loads(json.dumps(replay, allow_nan=False)) == ref
    assert all(
        abs(a - 0.8) < 1e-12
        for row in ref["rows"].values()
        for a in row["relationOff"]["rates"]
    )
    return outputs[0]


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(verify(), indent=2, sort_keys=True, allow_nan=False))
