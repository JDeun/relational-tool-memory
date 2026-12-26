"""R2789–2793. Learn how far to undo the effect of a temporary record after return."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_reference_fit as ref
import rtm_carry_online_current_pool_regime_paths_score as paths
import torch

model = ref.model
joint = ref.joint
train = ref.base.train
TRAIN, DEV = (
    ["da54b239211a1936fa4db6f50875ee251051b70902a8b45cdfc9a44c0864ad9d", "de04814bf15ee7d2dbbeaa78fdc7972dcc180bf4d7fccc46d961c2f1f12416b1"]
)
PATH = ref.PATH.with_name("rtm-autoresearch-2793-reversion.npz")
FIT = ("internal", "direct", "mixed", "mlp6", "mlp64")
READ = (*FIT, "relationOff")
ALL = ("common", "constant", *FIT)


def features(columns, b, f, stats, pooled):
    pred, _ = paths.replace(b, f, stats, pooled)
    delta = pred["return"] - f
    before, after = stats[..., 0, 0], stats[..., 0, 2]
    add = np.stack(
        [before, after, after - before, delta, abs(delta), delta * (f - b)], -1
    )
    x = np.concatenate([joint.traces.features(columns, f - b, True), add], -1)
    assert x.shape == (*f.shape, 20) and np.isfinite(x).all()
    assert not delta[after == 0].any()
    return pred, x, delta


def batch():
    b, full, y, when, wrong = train.paths()
    columns, f, active = train.features(b, full, when, np.arange(4), wrong)
    stats, pooled = paths.load("train", TRAIN)
    active = np.broadcast_to(active, f.shape)
    assert not stats[~active].any()
    _, x, delta = features(columns, np.broadcast_to(b, f.shape), f, stats, pooled)
    with np.load(train.data.PATH) as a:
        rows, dev = a["x"], a["test_x"]
    np.testing.assert_array_equal(rows[..., 1, 3], wrong)
    return tuple(torch.from_numpy(q) for q in (rows, x, f, delta, y, dev))


def strength(z, interaction, common, x):
    coeff = common + z @ interaction
    return (coeff[..., None, :] * x).sum(-1).sigmoid()


def learn(reader, data, refs, k, fixed):
    rows, x, f, delta, y, _ = data
    weight = torch.from_numpy(train.W)
    if k in FIT:
        w, init = joint.initialize(k)
        t = x.new_zeros((4, 20))
        # The second write (or MLP output) starts at zero. Both factors
        # zero at once would suppress the gradient through their product.
        t[:, :14] = init[1:]
        params = [w, t]
    else:
        w = x.new_empty(0)
        t = x.new_zeros(1 if k == "constant" else 20)
        params = [t]
    opt = torch.optim.Adam([v.requires_grad_() for v in params], lr=0.01)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        if k in FIT:
            combined = torch.cat((rows[i].reshape(36, 2, 8), refs.reshape(8, 2, 8)))
            raw = joint.read(reader, combined, w, k).tanh()
            z = ref.offset(
                raw[:36].reshape(9, 4, 4), raw[36:].reshape(2, 4, 4), rows[i]
            )
            a = strength(z, t, fixed, x[i])
        else:
            a = (x[i, ..., : len(t)] @ t).sigmoid()
        p = f[i] + a * delta[i]
        loss = (weight @ (p - y[i]).square().sum(-1)).mean()
        loss.backward()
        assert all(v.grad.isfinite().all() for v in params)
        opt.step()
        losses.append(loss.item())
    if k in FIT:
        diff = (w.detach() - joint.initialize(k)[0]).abs()
        if k in joint.WIDTH:
            assert diff[17 * joint.WIDTH[k] : -4].max() > 0
        else:
            assert (diff.amax(dim=(1, 2)) > 0).all()
    return w.detach(), t.detach(), np.asarray(losses)


@torch.no_grad()
def predict(reader, dev, refs, saved):
    times = {}
    scores = []
    anchors = []
    for k in READ:
        w = torch.from_numpy(saved[k if k in FIT else "internal"])
        start = perf_counter()
        r = joint.read(reader, refs.reshape(8, 2, 8), w, k).reshape(2, 4, 4)
        s = torch.cat(
            [joint.read(reader, b, w, k) for b in dev.reshape(-1, 2, 8).split(256)]
        )
        times[k] = perf_counter() - start
        assert s.isfinite().all() and r.isfinite().all()
        if k == "relationOff":
            assert max(s.abs().max(), r.abs().max()) < 1e-10
            s.zero_()
            r.zero_()
        anchors.append(r.numpy())
        scores.append(s.reshape(*dev.shape[:-2], 4).numpy())
        print("read", k, times[k], flush=True)
    saved["scores"] = np.stack(scores)
    saved["ref_scores"] = np.stack(anchors)
    return times


def run(path):
    assert not PATH.exists() and not PATH.with_suffix(".json").exists()
    data = batch()
    refs = ref.anchors(data[0], torch.from_numpy(train.W))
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
        "input": np.array(train.old.SOURCE),
        "stats": np.array(TRAIN),
        "order": model.order().numpy(),
        "refs": refs.numpy(),
    }
    fixed = None
    for k in ALL:
        start = perf_counter()
        w, t, losses = learn(reader, data, refs, k, fixed)
        if k == "common":
            fixed = t.clone()
        saved[k] = w.numpy()
        saved[k + "_theta"] = t.numpy()
        saved[k + "_loss"] = losses
        times["train"][k] = perf_counter() - start
        print("train", k, times["train"][k], flush=True)
    dev = data[-1]
    probe = torch.cat((dev.reshape(-1, 2, 8)[::1728], refs.reshape(8, 2, 8)))
    saved["checks"] = joint.audit(reader, probe, torch.from_numpy(saved["internal"]))
    times["read"] = predict(reader, dev, refs, saved)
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
