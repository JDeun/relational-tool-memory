"""R1712. Replay both deliveries under each cross-fitted training schedule."""

import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_trust_cause_reply_fit as training
import rtm_trust_cause_reply_pairs as pairs
import torch

seal = training.seal
PATH = seal.root / "rtm-autoresearch-1712-training.npz"
TIMES = seal.root / "rtm-autoresearch-1712-times.json"


def prepare():
    assert seal.sha(training.data.PATH) == training.TRAIN
    records = []

    def replay(args, ledger, rates, ref, verify):
        assert verify
        latest, z, w = pairs.replay(args, ledger, rates, ref[..., 1].sum(-1))
        np.testing.assert_allclose(z[0], ref, atol=1e-10, rtol=0)
        records.append((z, w))
        return latest, z[2]

    # Reuse the exact version, fold and matched-source selection from R1695.
    with patch.object(training.last, "replay", replay):
        data, _ = training.data.prepare()
    with np.load(training.data.PATH, allow_pickle=False) as f:
        for k, v in data.items():
            np.testing.assert_array_equal(f[k], v)
    assert len(records) == 128

    def aligned(x):
        # Collection is version-major, R1039 groups stable and dynamic separately.
        return (
            x.reshape(8, 2, 8, *x.shape[1:])
            .swapaxes(0, 1)
            .reshape(128, *x.shape[1:])
            .swapaxes(0, 1)
        )

    z, w = [aligned(np.stack(x)) for x in zip(*records, strict=True)]
    np.testing.assert_allclose(z[2], data["without"], atol=1e-10, rtol=0)
    x, _, _ = training.net.base.training()
    np.testing.assert_allclose(
        z[0].reshape(-1, 8), 2 * x[:, 8:].numpy(), atol=1e-10, rtol=0
    )
    visible = training.trial.paired.teacher()["visible"]
    for v in (z, w):
        a = v.reshape(len(v), 2, 2, 4, 8, *v.shape[2:])
        np.testing.assert_allclose(
            a[:, :, 0][:, ~visible], a[:, :, 1][:, ~visible], atol=1e-10, rtol=0
        )
    return {
        "latest": data["latest"],
        "joint": z,
        "weight": w,
        "source": np.array(training.TRAIN),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    start = perf_counter()
    doc = prepare()
    elapsed = perf_counter() - start
    pairs.base.save(doc, PATH)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(
                {"run": 1712, "source": seal.sha(PATH), "seconds": elapsed}, f, indent=2
            )
            f.write("\n")
    print(elapsed)
