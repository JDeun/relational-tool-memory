"""R1833. Train on the verified, uncertainty-weighted contents of each slot."""

import numpy as np
import rtm_trust_analog_posterior as study
import torch

trial, mem = study.trial, study.mem
exp = trial.exp
ARMS = trial.ARMS
PATH = mem.data.root / "rtm-autoresearch-1833-learn.npz"
TIMES = mem.data.root / "rtm-autoresearch-1833-times.json"
LOCK = "eda74560a8c445e594a4f1e2063ecaf0c288eafc57adf1fe4702ebc3f604af13"


def update(prob, pick, wrong):
    # There may be no corruption. Slot zero of prob is the clean hypothesis.
    assert prob.shape[:-1] == pick.shape == wrong.shape
    one = np.eye(8)[pick + 1]
    allowed = np.where(wrong[..., None], one, 1 - one)
    remaining = prob * allowed
    result = remaining / remaining.sum(-1, keepdims=True)
    np.testing.assert_array_equal(
        np.take_along_axis(result, (pick + 1)[..., None], -1)[..., 0], wrong
    )
    return result


def encode(current, toggled, belief):
    assert current.shape == toggled.shape and current.shape[-1] == 72
    r = torch.from_numpy(belief[..., 1:, None])
    a, b = [v[..., :56].reshape(*v.shape[:-1], 7, 8) for v in (current, toggled)]
    val = (1 - r) * a + r * b
    return torch.cat([val.flatten(-2), current[..., 56:]], -1)


def inputs(pair, training, y, index, dist):
    clean, alt = trial.make(pair, exp.episodes(training, y), index, dist)
    m = training[0][2, ..., 1::2].sum(-1).ravel()[index]
    shown = np.logical_xor(y[index].astype(bool), trial.MASKS[:8, None, :])
    prob = study.posterior(shown, m, 0.5)
    pick = prob[..., 1:].argmax(-1)
    # The simulated store returns one comparison bit, never the fault location.
    wrong = np.take_along_axis(
        study.HIT.repeat(len(index), axis=1), pick[..., None], -1
    )[..., 0]
    revised = update(prob, pick, wrong)
    current = torch.stack([trial.combine(clean, alt, k) for k in trial.MASKS[:8]])
    opposite = torch.stack([trial.combine(alt, clean, k) for k in trial.MASKS[:8]])
    before = encode(current, opposite, prob)
    after = encode(current, opposite, revised)
    assert torch.equal(after[wrong], clean.expand_as(after)[wrong])
    return before, after, pick


def schedule():
    g = torch.Generator().manual_seed(183301)
    return torch.stack([torch.randperm(8, generator=g) for _ in range(896)], 1)


def fit(model, after, ctx, y, k):
    w = exp.initial().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    rates = mem.study.trial.RATES
    mass = torch.stack([1 - rates, rates], 1)
    steps = exp.order()
    states = schedule()
    trace = []
    for i, b in enumerate(steps):
        ident = states[i // 56, b]
        opt.zero_grad(set_to_none=True)
        s = exp.score(model, after[ident, b], w, k)
        if i == 0:
            assert s.abs().max() < 1e-10
        pred = mem.study.predict(tuple(t.reshape(3, 2, -1)[:, :, b] for t in ctx), s)
        wt = torch.where(ident == 0, s.new_tensor(4.0), s.new_tensor(4 / 7))
        loss = (wt * mass * (pred - y[b]).square()).sum(1).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        if i == 0:
            first = float(w.grad.norm())
            assert first > 0
        opt.step()
        trace.append(loss.item())
    return w.detach(), np.array(trace), first
