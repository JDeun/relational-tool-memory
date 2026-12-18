"""R2756–2760. Learn trust updates relative to eight training reference inputs."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_conditional_fit as base
import torch

model = base.model
joint = base.joint
PATH = base.PATH.with_name("rtm-autoresearch-2760-reference.npz")
LOCK = "d1d3ea9fe10546c7cfaf81c5b83072e55bc7abd0f791c8cf6b4bc9562f87e2f0"
FIT = ("internal", "direct", "mixed", "mlp6", "mlp64", "plainInternal", "plainDirect")
READ = (*FIT, "relationOff")
PLAIN = {"plainInternal": "internal", "plainDirect": "direct"}


def anchors(rows, weight):
    bit = rows[..., 1, 3]
    assert ((bit == 0) | (bit == 1)).all()
    refs = []
    for r in (0, 1):
        w = (bit == r) * weight[None, :, None]
        mass = w.sum((0, 1))
        assert (mass > 0).all()
        a = (rows * w[..., None, None]).sum((0, 1)) / mass[:, None, None]
        a[:, 1, 3] = r
        refs.append(a)
    return torch.stack(refs)


def common():
    assert model.sha(base.PATH) == LOCK
    with np.load(base.PATH) as f:
        t = torch.from_numpy(f["constant_theta"])
        assert t.shape == (3, 1, 14)
        return t


def offset(values, ref, x):
    bit = x[..., 1, 3].long()
    assert torch.equal(x[..., 1, 3], bit.to(x.dtype))
    return values - ref[bit, torch.arange(4)]


def gates(z, coeff, features):
    # z is already in tanh space. The first row is frozen.
    t = coeff[:, 0] + torch.einsum("...i,gij->...gj", z, coeff[:, 1:])
    return torch.einsum("...lj,...gj->...lg", features, t).sigmoid()


def learn(reader, batch, refs, k, fixed):
    rows, design, pair, y, _ = batch
    kind = PLAIN.get(k, k)
    w, t = base.initialize(kind)
    v = t[:, 1:].clone()
    opt = torch.optim.Adam([w.requires_grad_(), v.requires_grad_()], lr=0.01)
    weight = torch.from_numpy(base.train.W)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        x = rows[i]
        combined = x.reshape(-1, 2, 8)
        if k not in PLAIN:
            combined = torch.cat((combined, refs.reshape(8, 2, 8)))
        raw = joint.read(reader, combined, w, kind).tanh()
        z = raw[:36].reshape(9, 4, 4)
        if k not in PLAIN:
            z = offset(z, raw[36:].reshape(2, 4, 4), x)
        pred = base.blend(pair[i], gates(z, torch.cat((fixed, v), 1), design[i]))
        loss = (weight @ (pred - y[i]).square().sum(-1)).mean()
        loss.backward()
        assert all(p.grad.isfinite().all() for p in (w, v))
        opt.step()
        losses.append(loss.item())
    assert (w.detach() - base.initialize(kind)[0]).abs().max() > 0
    return w.detach(), torch.cat((fixed, v.detach()), 1), np.asarray(losses)


@torch.no_grad()
def evaluate(reader, dev, refs, saved):
    times = {}
    scores = []
    means = []
    for k in READ:
        kind = PLAIN.get(k, k)
        w = torch.from_numpy(saved["internal" if k == "relationOff" else k])
        start = perf_counter()
        r = (
            joint.read(reader, refs.reshape(8, 2, 8), w, kind).reshape(2, 4, 4)
            if k not in PLAIN
            else refs.new_zeros((2, 4, 4))
        )
        s = torch.cat(
            [joint.read(reader, b, w, kind) for b in dev.reshape(-1, 2, 8).split(256)]
        )
        times[k] = perf_counter() - start
        assert r.isfinite().all() and s.isfinite().all()
        if k == "relationOff":
            assert r.abs().max() < 1e-10 and s.abs().max() < 1e-10
            r.zero_()
            s.zero_()
        scores.append(s.reshape(*dev.shape[:-2], 4).numpy())
        means.append(r.numpy())
        print("read", k, times[k], flush=True)
    saved["scores"] = np.stack(scores)
    saved["ref_scores"] = np.stack(means)
    return times


def run(path):
    assert not PATH.exists() and not PATH.with_suffix(".json").exists()
    data = base.batch()
    refs = anchors(data[0], torch.from_numpy(base.train.W))
    fixed = common()
    start = perf_counter()
    reader = model.net.Reader(path)
    ordinary = reader.base.net.ordinary()
    ref = base.train.old.score.test
    assert model.sha(ref.PATHS["0.8B"]) == ref.LOCKS[0]
    with np.load(ref.PATHS["0.8B"]) as doc:
        np.testing.assert_array_equal(doc["mixed"], reader.h[False].numpy())
        assert float(doc["scale"]) == reader.scale[False]
    saved = {
        "names": np.array(READ),
        "order": model.order().numpy(),
        "common": fixed.numpy(),
        "refs": refs.numpy(),
        "control": np.array(LOCK),
        "input": np.array(base.train.old.SOURCE),
        "regimes": np.array(base.SOURCE),
    }
    times = {"setup": perf_counter() - start, "train": {}}
    print("ready", flush=True)
    for k in FIT:
        start = perf_counter()
        w, t, loss = learn(reader, data, refs, k, fixed)
        saved[k] = w.numpy()
        saved[k + "_theta"] = t.numpy()
        saved[k + "_loss"] = loss
        times["train"][k] = perf_counter() - start
        print("train", k, times["train"][k], flush=True)
    dev = data[-1]
    probe = torch.cat((dev.reshape(-1, 2, 8)[::1728], refs.reshape(8, 2, 8)))
    saved["checks"] = np.stack(
        [
            joint.audit(reader, probe, torch.from_numpy(saved[k]))
            for k in ("internal", "plainInternal")
        ]
    )
    times["read"] = evaluate(reader, dev, refs, saved)
    assert ordinary.shape == (6, 248320) and torch.equal(
        ordinary, reader.base.net.ordinary()
    )
    assert all(p.grad is None for p in reader.base.net.model.parameters())
    saved["ordinary"] = np.array([6, 0])
    model.save(PATH, saved)
    with PATH.with_suffix(".json").open("x") as f:
        print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
