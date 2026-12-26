"""R2826–2830. Write the evidence of one subsequent observation to relation memory."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_withhold_evidence_score as prior
import rtm_carry_online_current_pool_withhold_evidence_train as source
import torch

base = prior.fit
train = base.train
joint = base.joint
model = base.model
TRAIN = "e55e519ea067001eb1572076ce6558e6747979c5eb7b80bf0269c8c93155cd5d"
DEV = "53e2f39672b7f7ec5ebf0259d26b32f008fec691d68f11847bed1f8bdede3049"
COMMON = "b61a4d61d02efefc9349e97e6d511e42adb9a4313026f88949a47490b4cabe38"
PATH = base.PATH.with_name("rtm-autoresearch-2830-response-write.npz")
FIT = base.FIT
READ = (*FIT, "relationOff", "reversed")


def evidence(v):
    p, _, h, w = np.moveaxis(v, -1, 0)
    p, h = p.clip(0, 1), h.clip(0, 1)
    observed = w > 0
    index = observed.argmax(-1)
    denom = p * (1 - h) + h * (1 - p)
    s = np.divide(p - h, denom, out=np.zeros_like(p), where=denom > 0)
    first = np.take_along_axis(s, index[..., None], axis=-1)[..., 0]
    live = observed.cumsum(-1) > 0
    assert abs(first).max() <= 1 + 1e-12
    return first.clip(-1, 1), live


def rows(raw, e):
    r = raw[..., 1, :]
    np.testing.assert_allclose(r[..., 4], r[..., 3] - r[..., 2], rtol=0, atol=1e-13)
    pair = np.stack((raw, raw), axis=-3)
    pair[..., 0, 1, 4] = e
    pair[..., 1, 1, 4] = 0.0
    return pair


def inputs(training):
    split, lock = ("train", base.TRAIN) if training else ("dev", base.DEV)
    assert model.sha(prior.data.tree.PATHS[split]) == lock
    with np.load(prior.data.tree.PATHS[split]) as archive:
        expected = archive["stats"][..., 0, 2]
    v = prior.load(
        source.PATH if training else prior.data.PATH,
        TRAIN if training else DEV,
        expected,
        lock,
    )
    e, live = evidence(v)
    assert model.sha(train.data.PATH) == train.old.SOURCE
    with np.load(train.data.PATH) as f:
        pair = rows(f["x" if training else "test_x"], e)
    return pair, live


def fixed():
    assert model.sha(base.PATH) == COMMON
    with np.load(base.PATH) as doc:
        return torch.from_numpy(doc["common_theta"])


def gate(x, common, signal, t, live):
    offset = signal @ t
    s = x @ common + (x * offset[..., None, :]).sum(-1) * live
    return base.withhold(x[..., 15], s)


def learn(reader, data, common, k):
    pairs, live, x, f, delta, y = data
    weight = torch.from_numpy(train.W)
    if k == "scalar":
        w = x.new_empty(0)
        t = x.new_zeros((1, 20))
        params = [t]
    else:
        w, init = joint.initialize(k)
        t = x.new_zeros((4, 20))
        t[:, :14] = init[1:]
        params = [w, t]
    opt = torch.optim.Adam([p.requires_grad_() for p in params], lr=0.01)
    losslog = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        if k == "scalar":
            z = pairs[i, ..., 0, 1, 4:5]
        else:
            reads = (
                joint.read(reader, pairs[i].reshape(72, 2, 8), w, k)
                .tanh()
                .reshape(9, 4, 2, 4)
            )
            z = reads[..., 0, :] - reads[..., 1, :]
        a = gate(x[i], common, z, t, live[i])
        pred = f[i] + a * delta[i]
        loss = (weight @ (pred - y[i]).square().sum(-1)).mean()
        loss.backward()
        assert all(p.grad.isfinite().all() for p in params)
        opt.step()
        losslog.append(loss.item())
    if k in FIT:
        diff = (w.detach() - joint.initialize(k)[0]).abs()
        if k in joint.WIDTH:
            assert diff[17 * joint.WIDTH[k] : -4].max() > 0
        else:
            assert (diff.amax(dim=(1, 2)) > 0).all()
    return w.detach(), t.detach(), np.array(losslog)


@torch.no_grad()
def evaluate(reader, dev, saved):
    times = {}
    scores = []
    for k in READ:
        kind = "internal" if k == "reversed" else k
        w = torch.from_numpy(saved[k if k in FIT else "internal"])
        v = dev
        if k == "reversed":
            v = dev.clone()
            v[..., 0, 1, 4] *= -1
        start = perf_counter()
        raw = torch.cat(
            [joint.read(reader, x, w, kind) for x in v.reshape(-1, 2, 8).split(256)]
        )
        times[k] = perf_counter() - start
        assert raw.isfinite().all()
        if k == "relationOff":
            assert raw.abs().max() < 1e-10
            raw.zero_()
        scores.append(raw.reshape(*dev.shape[:-2], 4).numpy())
        print("read", k, times[k], flush=True)
    saved["scores"] = np.stack(scores)
    return times


def run(path):
    assert not PATH.exists() and not PATH.with_suffix(".json").exists()
    _, x, f, delta, y, _ = base.batch()
    pair, live = inputs(True)
    common = fixed()
    data = (torch.from_numpy(pair), torch.from_numpy(live), x, f, delta, y)
    dev = torch.from_numpy(inputs(False)[0])
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    control = train.old.score.test
    assert model.sha(control.PATHS["0.8B"]) == control.LOCKS[0]
    with np.load(control.PATHS["0.8B"]) as d:
        np.testing.assert_array_equal(reader.h[False].numpy(), d["mixed"])
        assert reader.scale[False] == float(d["scale"])
    times = {"setup": perf_counter() - start, "train": {}}
    saved = {
        "names": np.array(READ),
        "sources": np.array([TRAIN, DEV, COMMON]),
        "common": common.numpy(),
        "order": model.order().numpy(),
    }
    for k in ("scalar", *FIT):
        start = perf_counter()
        w, t, l = learn(reader, data, common, k)
        saved[k] = w.numpy()
        saved[k + "_theta"] = t.numpy()
        saved[k + "_loss"] = l
        times["train"][k] = perf_counter() - start
        print("train", k, times["train"][k], flush=True)
    probe = dev.reshape(-1, 2, 2, 8)[::1728].reshape(16, 2, 8)
    saved["checks"] = joint.audit(reader, probe, torch.from_numpy(saved["internal"]))
    times["read"] = evaluate(reader, dev, saved)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    assert all(v.grad is None for v in reader.base.net.model.parameters())
    saved["ordinary"] = np.array([6, 0])
    model.save(PATH, saved)
    with PATH.with_suffix(".json").open("x") as file:
        print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=file)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
