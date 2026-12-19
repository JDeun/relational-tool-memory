"""R2002. Compare withdrawing one response with replaying its contrary hypothesis."""

from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_withdrawal_policy as prev
import torch

data = prev.data
old = data.old
run = data.run
sha = data.sha
PATH = data.PATH.with_name("rtm-autoresearch-2002-replay-data.npz")


def replay(base, p, den, choices, i):
    rank, slot = choices[i, :, :1]
    joint = data.data.study.forecast(base, p, i, rank, slot)[0]
    ts = base["steps"][i]
    original = base["original"][i]
    word = run.IDS ^ original
    idx = run.indices(ts, base["offsets"][i], original)
    t = np.arange(64)
    loc = slot[0, word]
    bit = run.MASKS[run.IDS, loc]
    when = ts[rank[0, word]]
    out = np.broadcast_to(joint, (9, *joint.shape)).copy()
    for j, step in enumerate(ts):
        active = (t >= step) & (t >= when[:, None]) & (loc[:, None] != j)
        u, v = np.where(active)
        b = idx[u ^ (1 << j), v]
        out[j + 1, u, v] = p[loc[u], bit[u], b]
        np.testing.assert_array_equal(out[j + 1][~active], joint[~active])
    return out


def prepare():
    assert sha(data.PATH) == prev.LOCK
    original = data.data.training
    teacher = []

    def training():
        values, base, y = original()
        for i, steps in enumerate(base["steps"]):
            idx = run.indices(steps, base["offsets"][i], base["original"][i])[0]
            teacher.append(values[1, idx])
        return values, base, y

    with (
        patch.object(data.data, "training", training),
        patch.object(old, "forecasts", replay),
    ):
        doc = data.training()
    record, base, p, den, choices = old.prepare()
    assert sha(old.PATH) == data.LOCK
    old.verify(record)
    with np.load(data.data.tree.PATH, allow_pickle=False) as f:
        values = f["tree"]
    with patch.object(old, "forecasts", replay):
        test = data.build(base, values, p, den, choices, 199602)
    doc.update({"test_" + k: v for k, v in test.items()})
    with np.load(data.PATH, allow_pickle=False) as ref:
        for k in ("y", "paths", "test_paths"):
            np.testing.assert_array_equal(doc[k], ref[k])
        for k in ("", "test_"):
            a, b = doc[k + "prob"], ref[k + "prob"]
            np.testing.assert_array_equal(a[..., 0], b[..., 0])
            # The leave-one-out posterior is a convex combination of the two bits.
            assert np.all(a[..., 1] <= b[..., 1] + 1e-12) and np.all(
                a[..., 2] >= b[..., 2] - 1e-12
            )
            same = (doc[k + "sel"] == ref[k + "sel"]) & (doc[k + "sel"] != 0)
            x, prior = doc[k + "x"][same], ref[k + "x"][same]
            np.testing.assert_array_equal(x[:, 0], prior[:, 0])
            np.testing.assert_array_equal(
                x[:, 1, [0, 3, 4, 5, 6, 7]], prior[:, 1, [0, 3, 4, 5, 6, 7]]
            )
            np.testing.assert_allclose(
                (1 - x[:, 1, 3]) * x[:, 1, 1], prior[:, 1, 1], rtol=0, atol=2e-12
            )
    soft = np.stack(teacher)
    assert soft.shape == (128, 64) and 0 <= soft.min() <= soft.max() <= 1
    doc.update(teacher=soft, source=np.array(prev.LOCK), weight=data.WEIGHT)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    data.data.save(PATH, doc)
    for k in ("x", "test_x"):
        print(k, doc[k].shape, np.count_nonzero(doc[k][..., 1, 1]))
