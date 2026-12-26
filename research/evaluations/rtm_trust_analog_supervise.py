"""R1842. Add controlled training-only cause labels to the joint scoring rule."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_age_inputs as source
import rtm_trust_analog_tilt_fit as run
import torch

tilt, mem, learn, exp = run.variant, run.mem, run.learn, run.exp
PATH = mem.data.root / "rtm-autoresearch-1842-supervise.npz"
TIMES = mem.data.root / "rtm-autoresearch-1842-times.json"


def targets(y):
    _, phase, key = source.source.prior.teacher.pairing()
    train = source.b.fresh.read(source.PATH)
    assert train["training"] == key and phase.shape == (2, 2, 4, 8, 64)
    assert mem.data.seal.sha(mem.data.PATH) == mem.head.LOCK
    with np.load(mem.data.PATH, allow_pickle=False) as f:
        steps = f["trainSteps"]
        assert steps.shape == (128, 7)
        outcome = np.asarray(train["train"]["y"]).reshape(128, 64)
        np.testing.assert_array_equal(np.take_along_axis(outcome, steps, 1).ravel(), y)
        stage = np.take_along_axis(phase.reshape(128, 64), steps, 1)
        np.testing.assert_array_equal(
            np.bincount(stage.ravel()), [548, 69, 69, 105, 105]
        )
        a = stage[:32]
        b = stage[32:64]
        np.testing.assert_array_equal(a == 1, b == 2)
        np.testing.assert_array_equal(a == 2, b == 1)
        assert not stage[64:].any()
    return torch.from_numpy(stage.clip(max=3).ravel()), key


def objective(j, s, y, phase):
    weighted = j * tilt.factors(s)[None, None, :, :, None]
    prob = weighted / weighted.sum((-2, -1), keepdim=True)
    tool = (prob[..., 1].sum(-1) - y).square()
    label = torch.nn.functional.one_hot(phase, 4)
    cause = (prob.sum(-1) - label).square().sum(-1)
    return tool + 0.25 * cause


def fit(model, after, ctx, y, k, *, phase):
    w = exp.initial().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    e = mem.study.trial.RATES
    mass = torch.stack([1 - e, e], 1)
    states = learn.schedule()
    trace = []
    for i, b in enumerate(exp.order()):
        sid = states[i // 56, b]
        opt.zero_grad(set_to_none=True)
        s = tilt.score(model, after[sid, b], w, k)
        if i == 0:
            assert s.abs().max() < 1e-10
        costs = objective(ctx[:, :, b], s, y[b], phase[b])
        assert costs.shape == (3, 2, len(b))
        wt = torch.where(sid == 0, s.new_tensor(4.0), s.new_tensor(4 / 7))
        loss = (wt * mass * costs).sum(1).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        if i == 0:
            first = float(w.grad.norm())
            assert first > 0
        opt.step()
        trace.append(loss.item())
    return w.detach(), np.array(trace), first


def prepare(path):
    assert (
        mem.data.seal.sha(mem.PATH) == exp.LOCK
        and mem.data.seal.sha(learn.study.PATH) == learn.LOCK
    )
    phase, key = targets(mem.inputs()[1])

    def supervised(*args):
        return fit(*args, phase=phase)

    with (
        np.load(mem.PATH, allow_pickle=False) as f,
        np.load(learn.study.PATH, allow_pickle=False) as prior,
        patch.object(tilt, "fit", supervised),
    ):
        doc, times = run.prepare(path, f, prior)
    doc["training"] = np.array(key)
    doc["trainingPhase"] = phase.numpy()
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    mem.head.io.save(doc, times, PATH, TIMES, 1842)
