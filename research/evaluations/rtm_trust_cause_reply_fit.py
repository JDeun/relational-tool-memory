"""R1696. Write the belief without the latest reply and that reply's update."""

import sys
from pathlib import Path

import numpy as np
import rtm_trust_cause_reply_inputs as data
import torch

last, seal = data.last, data.seal
trial = last.net
net, ARMS = trial.net, trial.ARMS
TRAIN = "e473b4afdb52bbfd73e050ef772f4901152428f5fc20d1cec9093f5ae0114754"
PATH = seal.root / "rtm-autoresearch-1696-reply.npz"
TIMES = seal.root / "rtm-autoresearch-1696-times.json"


def transform(x):
    path, lock = {8192: (data.PATH, TRAIN), 16384: (last.PATH, data.HELD)}[len(x)]
    assert seal.sha(path) == lock
    with np.load(path, allow_pickle=False) as f:
        alt = torch.from_numpy(f["without"]).reshape(-1, 8)
        before = torch.from_numpy(f["latest"].ravel() < 0)
    if path == last.PATH:
        assert seal.sha(last.net.PATH) == last.LOCK
        with np.load(last.net.PATH, allow_pickle=False) as f:
            np.testing.assert_allclose(
                2 * x[:, 8:].numpy(), f["joint"][-1].reshape(-1, 8), atol=1e-10, rtol=0
            )
    assert alt.min() >= 0 and before.any()
    torch.testing.assert_close(
        alt.sum(1), torch.ones_like(alt[:, 0]), atol=1e-10, rtol=0
    )
    torch.testing.assert_close(alt[before], 2 * x[before, 8:], atol=1e-10, rtol=0)
    alt[before] = 2 * x[before, 8:]
    return torch.cat([alt / 2, x[:, 8:]], dim=1)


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
        transform=transform,
    )
    z = doc["joint"]
    np.testing.assert_allclose(z[5], z[7], rtol=0, atol=1e-10)
    with np.load(last.PATH, allow_pickle=False) as f:
        before = f["latest"].ravel() < 0
    for v in z:
        np.testing.assert_allclose(v[before], z[-1, before], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(v[:, [0, 3]], z[-1][:, [0, 3]])
        np.testing.assert_allclose(
            v[:, 1:3].sum((1, 2)), z[-1][:, 1:3].sum((1, 2)), rtol=0, atol=1e-10
        )
    doc.update(trainingReplies=np.array(TRAIN), heldReplies=np.array(data.HELD))
    trial.fit.save(doc | labels, times, PATH, TIMES, 1696)
