"""Reconstruct the four-state observables on the signed transfer panel."""

import numpy as np
import rtm_record_return_mixed as prior
import torch

b, study, audit, digest = prior.b, prior.study, prior.audit, prior.digest
PATH = prior.root / "rtm-autoresearch-1024-observations.json.gz"


def build():
    src = b.fresh.read(audit.inputs.PATH)
    assert digest(src) == audit.observations
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    panels = []
    for i, v in enumerate(audit.versions):
        entry = src["entries"][str(v)]
        with audit.transfer.active(v):
            pair, drift = study.data.batch(weights, entry, i + 4, 2)
        assert drift < 1e-10
        panels.append(np.stack(pair))
    states = np.stack(panels)
    assert states.shape == (4, 2, 8, 64, 2, 4, 2)
    assert states.min() >= 0
    np.testing.assert_allclose(states.sum((-2, -1)), 1.0, rtol=0, atol=1e-10)
    row = prior.source()
    for name, z in zip(("ignore", "apply"), (0, 1), strict=True):
        np.testing.assert_allclose(
            states[..., z, :, 1].sum(-1), row["outcome"][name], rtol=0, atol=1e-12
        )
    np.testing.assert_allclose(
        states[..., 1, 3, :].sum(-1), row["forecasts"]["original"], atol=1e-12, rtol=0
    )
    return {"run": 1024, "source": audit.observations, "states": states.tolist()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = build()
    b.fresh.write(PATH, doc)
    print(digest(doc))
