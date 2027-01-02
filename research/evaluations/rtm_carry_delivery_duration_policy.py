"""R1966. Fit response differences to cumulative conditional forecast benefits."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_duration as labels
import torch

prior = labels.model
data = labels.data
LOCK = "ff19c9c59491f714fa987e2b488bf53472788547486b8f3112af87b5ac87a14a"
REF = "e449d561f08f92f1e8183dda695f78d51f3c9e6a17bb9d93eb2bc60e450d51ca"
PATH = data.PATH.with_name("rtm-autoresearch-1966-duration-policy.npz")
TIMES = PATH.with_name("rtm-autoresearch-1966-times.json")


def targets():
    assert data.sha(labels.PATH) == LOCK
    with np.load(labels.PATH, allow_pickle=False) as f:
        assert (
            str(f["source"]) == prior.policy.LOCK
            and str(f["previous"]) == prior.old.LOCK
        )
        np.testing.assert_allclose(
            f["advantage"], f["instant"] + f["later"], rtol=0, atol=1e-12
        )
        a = torch.from_numpy(f["advantage"] * f["eligible"])
        assert a.shape == (128, 254) and a.isfinite().all()
        return a


def prepare(path):
    assert data.sha(prior.PATH) == REF
    with patch.object(prior.old, "targets", targets):
        doc, times = prior.prepare(path)
    with np.load(prior.PATH, allow_pickle=False) as f:
        for k in (
            "source",
            "reference",
            "schedule",
            "off",
            "names",
            "prompt",
            "ids",
            "checkNames",
            "ordinary",
            "siblings",
            "prior",
            "advantage",
        ):
            np.testing.assert_array_equal(doc[k], f[k])
    doc.update(
        previousAdvantage=doc["advantage"],
        advantage=np.array(LOCK),
        contrast=np.array(REF),
    )
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    data.save(PATH, doc)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    print(doc["checks"])
