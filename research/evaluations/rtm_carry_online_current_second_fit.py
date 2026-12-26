"""R3189–3191. Train the second review at a fixed delay and replay six panels."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_second_train as train
import torch

base = train.rank
rank = base.rank
model = train.model
TRAIN = "d0a95005208e6fde8c6c3d09e16bcd120d15e7f6c4af4174478f54390436cfa9"
INPUT = "0007c352f3c08abd864dac87957343faf6df8e8cb5977b4a2a3aee86af2cbc70"
PATH = base.PATH.with_name("rtm-autoresearch-3191-second-fit.npz")
FIT = base.KINDS[:4]


def load():
    assert model.sha(train.PATH) == TRAIN
    with np.load(train.PATH) as f:
        assert f["errors"].max() < 1e-11 and str(f["source"]) == model.sha(
            train.prior.PATH
        )
        x = torch.from_numpy(f["x"])
        r = torch.from_numpy(f["reward"])
    assert x.shape == (128, 9, 5, 2, 8) and r.shape == (128, 9, 5)
    assert x.isfinite().all() and r.isfinite().all()
    return x, r


def loss(scores, reward):
    return -(rank.W @ ((2 * scores).softmax(-1) * reward).sum(-1))


def fit(reader, x, reward, k):
    w = model.policy.policy.initial(k).requires_grad_()
    assert w.numel() == (127 if k == "mlp" else 128)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        raw = model.read(reader, x[i].reshape(-1, 2, 8), w, k).reshape(9, 5)
        cost = loss(rank.logits(x[i, :, :, 1, 3], raw), reward[i])
        cost.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(cost.item())
    return w.detach().numpy(), np.array(losses)


@torch.no_grad()
def predict(reader, doc, rows, times):
    doc["audit"] = model.audit(
        reader, rows[:: len(rows) // 16], torch.from_numpy(doc["w_internal"])
    )
    for k in base.KINDS:
        w = torch.from_numpy(doc["w_" + (k if k in FIT else "internal")])
        start = perf_counter()
        value = torch.cat(
            [model.read(reader, b, w, rank.route(k)) for b in rows.split(256)]
        )
        times["read"][k] = perf_counter() - start
        assert value.isfinite().all()
        if k == "relationOff":
            assert value.abs().max() < 1e-10
            value.zero_()
        if k in ("mixed", "linearized"):
            matrix = w[0] @ reader.h[False][3] @ w[1].T / reader.scale[False]
            check = ((rows[:, 0] @ matrix) * rows[:, 1]).sum(-1)
            torch.testing.assert_close(check, value, atol=1e-10, rtol=0)
        doc[k] = value.numpy()
        print("read", k, times["read"][k], flush=True)


def run(path):
    x, r = load()
    assert model.sha(base.PATH) == INPUT and model.sha(rank.PATH) == base.WEIGHT
    with np.load(base.PATH) as ref:
        rows = torch.from_numpy(ref["x"])
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    schedule = model.order().numpy()
    with np.load(rank.PATH) as f:
        np.testing.assert_array_equal(schedule, f["order"])
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
    times = {"setup": perf_counter() - start, "fit": {}, "read": {}}
    doc = {"train": np.array(TRAIN), "input": np.array(INPUT), "order": schedule}
    for k in FIT:
        start = perf_counter()
        doc["w_" + k], doc["loss_" + k] = fit(reader, x, r, k)
        times["fit"][k] = perf_counter() - start
        print("fit", k, times["fit"][k], flush=True)
    predict(reader, doc, rows, times)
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
