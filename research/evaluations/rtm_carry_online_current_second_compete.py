"""R3203–3207. Optimize second review allocation between two concurrent histories."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_second_fit as old
import torch

PATH = old.PATH.with_name("rtm-autoresearch-3207-second-compete.npz")
model = old.model
W = old.rank.W


def order():
    rng = np.random.default_rng(320301)
    seq = np.stack([rng.permutation(32) + 32 * g for _ in range(4) for g in range(4)])
    return seq.reshape(256, 2)


def loss(z, r):
    left = torch.sigmoid(2 * (z[0, :, None] - z[1, None, :]))
    return -(W @ (left * r[0, :, None] + (1 - left) * r[1, None, :]) @ W)


def fit(reader, rows, r, k):
    w = model.policy.policy.initial(k).requires_grad_()
    assert w.numel() == (127 if k == "mlp" else 128)
    optimizer = torch.optim.Adam([w], lr=0.01)
    losses = []
    for idx in order():
        optimizer.zero_grad(set_to_none=True)
        x = rows[idx]
        value = model.read(reader, x.reshape(18, 2, 8), w, k).reshape(2, 9)
        cost = loss(old.rank.logits(x[:, :, 1, 3], value), r[idx])
        cost.backward()
        assert w.grad.isfinite().all()
        optimizer.step()
        losses.append(cost.item())
    return w.detach().numpy(), np.array(losses)


def run(path):
    x, r = old.load()
    assert model.sha(old.base.PATH) == old.INPUT
    with np.load(old.base.PATH) as f:
        pick = f["index"][..., -1]
        unique, idx = np.unique(pick.ravel(), return_inverse=True)
        rows = torch.from_numpy(f["x"][unique])
    assert not rows[:, 1, 1].any() and not x[:, :, -1, 1, 1].any()
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    assert model.sha(old.rank.PATH) == old.base.WEIGHT
    with np.load(old.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
    doc = {
        "input": np.array(old.INPUT),
        "train": np.array(old.TRAIN),
        "unique": unique,
        "index": idx.reshape(pick.shape),
        "order": order(),
    }
    times = {"setup": perf_counter() - start, "fit": {}, "read": {}}
    for k in old.FIT:
        start = perf_counter()
        doc["w_" + k], doc["loss_" + k] = fit(reader, x[:, :, -1], r[:, :, -1], k)
        times["fit"][k] = perf_counter() - start
        print("fit", k, times["fit"][k], flush=True)
    old.predict(reader, doc, rows, times)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 0])
    model.save(PATH, doc)
    if not PATH.with_suffix(".json").exists():
        PATH.with_suffix(".json").write_text(
            json.dumps(times, sort_keys=True, indent=2) + "\n"
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
