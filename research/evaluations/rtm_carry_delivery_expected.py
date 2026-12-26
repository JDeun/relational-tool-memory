"""R1915. Replace only the immediate term with its conditional forecast risk."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_delivery_policy as prior
import torch

data = prior.data
PATH = prior.PATH.with_name("rtm-autoresearch-1915-expected.npz")
TIMES = PATH.with_name("rtm-autoresearch-1915-times.json")
LOCK = "34b9b7665cf1c792607b1e5231ad9fbab3f8ad822f3521eedd95032c051cb0dd"


def immediate(x, bits, y):
    # Only counterfactual training targets use the original signed bits.
    past, current = x.unbind(-2)
    received = past[..., 0]
    error = received != bits[:, None, :]
    p0, p1 = current[..., 3], current[..., 4]
    actual = (torch.where(error, p1, p0) - y[:, None, None]).square()
    z, b = current[..., 0], current[..., 2]
    conditional = b * (1 - b) - current[..., 6]
    ref = (1 - z) * p0 * (1 - p0) + z * p1 * (1 - p1)
    torch.testing.assert_close(conditional, ref, rtol=0, atol=1e-11)
    return actual, conditional


def batch():
    x, c, p, test = prior.inputs()
    acq = data.receipts
    assert data.tree.sha(acq.PATH) == data.TRAIN
    rows = acq.prior.b.fresh.read(acq.PATH)["rows"]
    bits = torch.tensor([[r["bit"] for r in h["checks"][:4]] for h in rows])
    step = torch.tensor([h["checks"][3]["step"] for h in rows])
    archive, _ = acq.prior.data.timing.read()
    y = torch.tensor(
        [r["y"] for r in archive["sets"][:4]], dtype=torch.float64
    ).reshape(128, 64)
    actual, conditional = immediate(x, bits, y[torch.arange(128), step])
    left = c - actual
    assert left.min() > -1e-11 and conditional.min() > -1e-11
    return (x, left + conditional, p, test), torch.stack((actual, conditional)).numpy()


def prepare(path):
    assert prior.study.sha(prior.PATH) == LOCK
    inputs, terms = batch()
    doc, times = prior.prepare(path, batch=inputs)
    with np.load(prior.PATH, allow_pickle=False) as old:
        for k in (
            "names",
            "prompt",
            "ids",
            "off",
            "source",
            "schedule",
            "ordinary",
            "checkNames",
        ):
            np.testing.assert_array_equal(doc[k], old[k])
    doc["prior"] = np.array(LOCK)
    doc["immediate"] = terms
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(prior.study.sha(PATH), doc["checks"])
