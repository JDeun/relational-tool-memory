"""R2404–2406. Learn what to retrieve, conditional on a fixed decision time."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_rank_data as data
import rtm_carry_online_current_recall_score as previous
import torch

model = data.model
FIT = ("internal", "direct", "mixed", "mlp", "receipt")
READ = (*FIT, "relationOff", "linearized")
PATH = data.PATH.with_name("rtm-autoresearch-2406-rank.npz")
BLOCKS = (slice(1, 3), slice(3, 6), slice(6, 10))
W = torch.from_numpy(previous.test.W)


def load(lock, development=False):
    assert (
        model.sha(data.PATH) == lock
        and model.sha(data.old.data.PATH) == data.old.SOURCE
    )
    source = previous.memory.PATH if development else data.PATH
    if development:
        assert model.sha(source) == previous.LOCK
    with np.load(source) as f, np.load(data.old.data.PATH) as g:
        x = g["test_x" if development else "x"]
        steps, flips, grid = f["steps"], f["flips"], f["grid"]
        assert f["checks" if not development else "errors"].max() < 1e-12
        live, receipt, e = data.inputs(x, grid, steps)
        for b in (live, receipt):
            data.audit(b, flips)
        values = [live, receipt, e]
        if not development:
            assert str(f["source"]) == data.SOURCE
            values.append(f["reward"])
    return tuple(torch.from_numpy(b) for b in values)


def expected(z, reward):
    assert z.shape == reward.shape and z.shape[-1] == 10
    gains = [((2 * z[..., s]).softmax(-1) * reward[..., s]).sum(-1) for s in BLOCKS]
    return torch.stack(gains, -1).mean(-1)


def logits(e, score):
    return torch.log(e + 1e-5) + 2 * torch.tanh(score)


def route(k):
    return {"receipt": "internal", "linearized": "mixed"}.get(k, k)


def fit(reader, batch, k):
    live, receipt, e, r = batch
    x = receipt if k == "receipt" else live
    w = model.policy.policy.initial(route(k)).requires_grad_()
    assert w.numel() == (127 if k == "mlp" else 128)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        raw = model.read(reader, x[i].reshape(-1, 2, 8), w, route(k)).reshape(9, 10)
        loss = -(W @ expected(logits(e[i], raw), r[i]))
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach(), np.array(losses)


@torch.no_grad()
def predict(reader, stored, batch):
    live, receipt, e = batch
    values = []
    times = {}
    checks = []
    for k in READ:
        v = receipt if k == "receipt" else live
        rows = v.reshape(-1, 2, 8)
        w = torch.from_numpy(stored[k if k in FIT else "internal"])
        if k in ("internal", "receipt"):
            checks.append(model.audit(reader, rows[:: len(rows) // 16], w))
        start = perf_counter()
        score = torch.cat([model.read(reader, b, w, route(k)) for b in rows.split(256)])
        times[k] = perf_counter() - start
        print("read", k, times[k], flush=True)
        assert score.isfinite().all()
        if k == "relationOff":
            assert score.abs().max() < 1e-10
            score.zero_()
        if k in ("mixed", "linearized"):
            matrix = w[0] @ reader.h[False][3] @ w[1].T / reader.scale[False]
            pred = ((rows[:, 0] @ matrix) * rows[:, 1]).sum(-1)
            torch.testing.assert_close(pred, score, rtol=0, atol=1e-10)
            stored[k + "_matrix"] = matrix.numpy()
        values.append(score.reshape(e.shape).numpy())
    stored["checks"] = np.stack(checks)
    stored["scores"] = np.stack(values)
    return times


def run(path, lock):
    train = load(lock)
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    schedule = model.order().numpy()
    original = previous.prev.fit.WEIGHTS
    assert model.sha(original) == previous.test.old.study.LOCK
    with np.load(original) as ref:
        np.testing.assert_array_equal(schedule, ref["schedule"])
        assert reader.scale[False] == float(ref["scale"])
    stored = {
        "train": np.array(lock),
        "input": np.array(previous.LOCK),
        "names": np.array(READ),
        "order": schedule,
        "h": reader.h[False].numpy(),
        "scale": np.array(reader.scale[False]),
    }
    times = {"setup": perf_counter() - start, "train": {}}
    for k in FIT:
        start = perf_counter()
        w, loss = fit(reader, train, k)
        times["train"][k] = perf_counter() - start
        print("train", k, times["train"][k], flush=True)
        stored[k] = w.numpy()
        stored[k + "_loss"] = loss
    times["read"] = predict(reader, stored, load(lock, True))
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    stored["ordinary"] = np.array([6, 0])
    model.save(PATH, stored)
    if not PATH.with_suffix(".json").exists():
        with PATH.with_suffix(".json").open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), sys.argv[2])
