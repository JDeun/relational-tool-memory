"""R1760. Rebuild the noisy upstream training belief on the original folds."""

from unittest.mock import patch

import numpy as np
import rtm_trust_cause_reply_training as train
import rtm_trust_cause_source as source
import rtm_trust_cause_source_limit as limit
import torch

reader = source.reader
PATH = reader.root / "rtm-autoresearch-1760-beliefs.npz"


def prepare():
    assert reader.sha(train.PATH) == reader.early.seal.hist.TRAIN
    records = []
    original = train.pairs.replay

    def replay(args, ledger, h, ref):
        assert args[3] == source.ORIGINAL
        records.append(source.replay(args[:3], ledger, h, "all"))
        return original(args, ledger, h, ref)

    with patch.object(train.pairs, "replay", replay):
        old = train.prepare()
    with np.load(train.PATH, allow_pickle=False) as f:
        for k, v in old.items():
            np.testing.assert_array_equal(f[k], v)
    assert len(records) == 128

    def align(seq):
        x = np.stack(seq)
        return (
            x.reshape(8, 2, 8, *x.shape[1:])
            .swapaxes(0, 1)
            .reshape(x.shape)
            .swapaxes(0, 1)
        )

    w, z = map(align, zip(*records, strict=True))
    q, first = source.transform(old["weight"], old["joint"])
    count = (old["latest"] == np.arange(64)).cumsum(1)
    assert (count[:, -1] == 8).all()
    for a, b in ((q, w), (first, z)):
        np.testing.assert_allclose(
            a[:, count <= 1], b[:, count <= 1], atol=1e-10, rtol=0
        )
    np.testing.assert_allclose(z.sum((-1, -2)), 1, atol=1e-10, rtol=0)
    seen = count > 0
    np.testing.assert_allclose(
        (w[..., None, None] * z[:2]).sum(0)[seen], z[2][seen], atol=1e-10, rtol=0
    )
    assert reader.sha(source.PATH) == limit.SOURCE
    return {
        "source": np.array(reader.sha(train.PATH)),
        "held": np.array(limit.SOURCE),
        "joint": z,
        "weight": w,
        "latest": old["latest"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    train.pairs.base.save(prepare(), PATH)
