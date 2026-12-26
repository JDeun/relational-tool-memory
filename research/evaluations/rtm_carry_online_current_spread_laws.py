"""R2646. Prepare three scope choices for each feasible verification. No outcomes."""

from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_pool_propagate as model
import rtm_carry_online_current_spread_responses as source
import torch

data = source.source
panel = data.panel
PATH = source.PATH.with_name("rtm-autoresearch-2646-scopes.npz")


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
                yield (
                    data.trial.mix.tree.tree(args, slots),
                    int(bits @ (1 << np.arange(8))),
                    args[3],
                )


def verify(d, f, j):
    assert str(d["input"]) == source.model.sha(source.PATH)
    q = d["q"]
    assert q.shape == (256, 9, 4, 64, 3) and np.isfinite(q).all()
    assert q.min() >= 0 and q.max() <= 1 + 1e-12
    b = f["base"][:, :, None, :]
    active = np.arange(64) >= f["steps"][:, None, :4, None] + 2
    expected = np.where(
        active,
        f["verified"][np.arange(256)[:, None, None], np.arange(9)[None, :, None], j],
        b,
    )
    np.testing.assert_allclose(q[..., 2], expected, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(
        np.where(active[..., None], 0, q),
        np.where(active[..., None], 0, np.broadcast_to(b[..., None], q.shape)),
    )
    n, err = data.inputs.twin.prior.prefix.audit(
        q.swapaxes(2, 3).reshape(256, 9, 64, 12), f["steps"], f["flips"]
    )
    assert n > 0 and err < 1e-10
    return q


def prepare():
    laws = model.priors()
    with np.load(source.PATH) as a, np.load(data.PATH) as f:
        for key, v in source.prepare().items():
            np.testing.assert_array_equal(a[key], v)
        j = a["j"]
        steps, flips, b = f["steps"], f["flips"], f["base"]
        predictions = []
        for i, (tree, bits, t) in enumerate(rows()):
            np.testing.assert_array_equal(steps[i], t)
            wrong = (flips[i, :, None] >> j[i]) & 1
            q, _ = model.forecasts(
                tree, laws, 0, steps[i], bits ^ flips[i], j[i], wrong, b[i]
            )
            predictions.append(q)
        doc = {
            "input": np.array(source.model.sha(source.PATH)),
            "q": np.stack(predictions),
        }
        verify(doc, f, j)
        return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    source.model.save(PATH, prepare())
