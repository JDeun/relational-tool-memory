"""R2801–2804. Withhold a verified update while a past rule may have expired."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_reference_fit as ref
import rtm_carry_online_current_pool_reversion_fit as prior
import torch

model = ref.model
joint = ref.joint
train = ref.base.train
TRAIN, DEV = prior.TRAIN, prior.DEV
PATH = ref.PATH.with_name("rtm-autoresearch-2804-withhold.npz")
FIT = ("internal", "direct", "mixed", "mlp6", "mlp64")
READ = (*FIT, "relationOff")
ALL = ("common", "constant", *FIT)


def batch():
    rows, x, f, _, y, dev = prior.batch()
    # Input column eight stores f-b, computed before the history trace.
    assert torch.equal(x[..., 8].abs(), x[..., 4])
    return rows, x, f, -x[..., 8], y, dev


def withhold(z, s):
    # Probability endpoints have fixed decisions even if the offset is large.
    z = z.clamp(0, 1)
    safe = torch.where((z == 0) | (z == 1), 0.5, z)
    a = (0.5 + 0.25 * torch.logit(safe) + s).clamp(0.0, 1.0)
    return torch.where((z == 0) | (z == 1), z, a)


def strength(signal, interaction, common, x):
    coeff = common + signal @ interaction
    return withhold(x[..., 15], (coeff[..., None, :] * x).sum(-1))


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
        t[0] = 1.0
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
            a = withhold(x[i, ..., 15], x[i, ..., : len(t)] @ t)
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
    times["read"] = prior.predict(reader, dev, refs, saved)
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
