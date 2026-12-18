"""R2731. Rebuild the regime posterior for unseen histories before collecting answers."""

from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_boundary_responses as source
import rtm_carry_online_current_pool_regimes as reg
import torch

data = source.source
panel = data.panel
PATH = source.PATH.with_name("rtm-autoresearch-2731-regimes.npz")


def rows():
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    hazard = panel.prior.training_hazard()
    items = panel.b.fresh.read(panel.PATH)["entries"]
    with patch.object(panel.prior, "fresh", panel.fresh):
        for item in items:
            for j, _, args, _ in panel.prior.histories(item, weights, hazard):
                checks = item["checks"][j]
                slots = np.array([c["branch"] for c in checks])
                bits = np.array([c["bit"] for c in checks])
                yield args, slots, bits


def baseline(f, j):
    active = np.arange(64) >= f["steps"][:, None, :4, None] + 2
    return np.where(
        active,
        f["verified"][np.arange(256)[:, None, None], np.arange(9)[None, :, None], j],
        f["base"][:, :, None],
    )


def verify(doc, f, j):
    assert str(doc["input"]) == source.model.sha(source.PATH)
    summary = doc["stats"]
    assert summary.shape == (256, 9, 4, 64, 4)
    checks = doc["checks"]
    assert (
        checks.shape == (5,)
        and checks[:3].max() < 1e-11
        and checks[3] > 0
        and checks[4] < 1e-10
    )
    reg.validate(summary, f["base"][:, :, None], baseline(f, j))
    n, err = reg.prior.hull.score.trial.prefix.audit(
        summary.swapaxes(2, 3).reshape(256, 9, 64, 16), f["steps"], f["flips"]
    )
    assert n == checks[3] and err == checks[4]


def prepare():
    with np.load(source.PATH) as a, np.load(data.PATH) as f:
        for key, v in source.prepare().items():
            np.testing.assert_array_equal(a[key], v)
        j = a["j"]
        summary, checks = reg.collect(rows(), f["steps"], f["flips"], j, baseline(f, j))
        doc = {
            "stats": summary,
            "checks": np.array(checks),
            "input": np.array(source.model.sha(source.PATH)),
        }
        verify(doc, f, j)
        return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    source.model.save(PATH, prepare())
