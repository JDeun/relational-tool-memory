"""R1690. Write neutral cause odds and the observed change in those odds."""

import sys
from pathlib import Path

import numpy as np
import rtm_trust_balance as balance
import rtm_trust_cause_conditional_fit as trial
import torch

seal, net, ARMS = trial.seal, trial.net, trial.ARMS
PATH = seal.root / "rtm-autoresearch-1690-neutral.npz"
TIMES = seal.root / "rtm-autoresearch-1690-times.json"


def neutral(x):
    arr, _ = balance.encode(x.numpy())
    assert arr.shape == tuple(x.shape)
    out = torch.from_numpy(arr)
    assert torch.equal(out[:, 8:], x[:, 8:])
    a, b = out.chunk(2, dim=1)
    torch.testing.assert_close(a[:, 2:6].sum(1), b[:, 2:6].sum(1), rtol=0, atol=1e-12)
    assert torch.equal(a[:, :2], b[:, :2]) and torch.equal(a[:, 6:], b[:, 6:])
    return out


def odds(z):
    c, f = z[:, 1:3].sum(-1).T
    mask = (c > 0) & (f > 0)
    out = []
    for power in (2.0, 0.5, 0.0):
        v = z.copy()
        weights = v[mask, 1:3].sum(-1, keepdims=True)
        p = weights**power
        p = p / p.sum(1, keepdims=True)
        v[mask, 1:3] = v[mask, 1:3] / weights * p * weights.sum(1, keepdims=True)
        np.testing.assert_array_equal(v[~mask], z[~mask])
        np.testing.assert_allclose(v.sum((1, 2)), 1, atol=1e-10, rtol=0)
        out.append(v)
    return np.stack(out)


if __name__ == "__main__":
    torch.set_num_threads(4)
    labels = trial.paired.teacher()
    doc, times = trial.fit.prepare(
        Path(sys.argv[1]),
        trial.Reader,
        net.KINDS,
        ARMS,
        net.initial(),
        torch.from_numpy(labels["state"]),
        transform=neutral,
    )
    z = doc["joint"]
    np.testing.assert_allclose(z[5], z[7], rtol=0, atol=1e-10)
    for v in z:
        np.testing.assert_array_equal(v[:, [0, 3]], z[7][:, [0, 3]])
        np.testing.assert_allclose(
            v[:, 1:3].sum((1, 2)), z[7][:, 1:3].sum((1, 2)), rtol=0, atol=1e-10
        )
    doc["odds"] = odds(z[-1])
    doc["versions"] = np.array(["square", "sqrt", "equal"])
    trial.fit.save(doc | labels, times, PATH, TIMES, 1690)
