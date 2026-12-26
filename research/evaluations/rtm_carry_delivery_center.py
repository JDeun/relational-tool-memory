"""R1956. Training-only mean of the two memory inputs under the delivery mixture."""

import numpy as np
import rtm_carry_delivery_stopping_policy as policy
import torch

data = policy.data
PATH = data.PATH.with_name("rtm-autoresearch-1956-center.npz")


def center(x, q):
    assert x.shape == (len(q), 254, 2, 8) and q.shape == (len(x), 256)
    torch.testing.assert_close(q.sum(-1), torch.ones_like(q[:, 0]), rtol=0, atol=1e-12)
    mass = torch.cat([q.reshape(len(q), -1, 2**j).sum(1) for j in range(1, 8)], dim=1)
    torch.testing.assert_close(
        mass.sum(1), torch.full_like(q[:, 0], 7), rtol=0, atol=1e-12
    )
    mean = (x * mass[..., None, None]).sum((0, 1)) / (len(x) * 7)
    check = sum((x[:, ix] * q[..., None, None]).sum((0, 1)) for ix in policy.INDEX) / (
        len(x) * 7
    )
    torch.testing.assert_close(check, mean, atol=1e-12, rtol=0)
    torch.testing.assert_close(
        ((x - mean) * mass[..., None, None]).mean((0, 1)),
        torch.zeros_like(mean),
        rtol=0,
        atol=1e-14,
    )
    return mean


def prepare():
    assert data.sha(data.PATH) == policy.LOCK
    with np.load(data.PATH, allow_pickle=False) as f:
        mean = center(torch.from_numpy(f["x"]), torch.from_numpy(f["prob"]))
    return {"source": np.array(policy.LOCK), "mean": mean.numpy()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    data.save(PATH, doc)
    print(doc["mean"])
