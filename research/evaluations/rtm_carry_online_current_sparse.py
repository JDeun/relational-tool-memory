"""R2130. Replay a causal eight-read budget without changing the tool schedule."""

import sys

import numpy as np
import rtm_carry_online_current_prefix as prefix
import torch

trial = prefix.trial
model = trial.model
PATH = trial.PATH.with_name("rtm-autoresearch-2130-sparse.npz")
POLICIES = ("trigger", "immediate", "first", "retain", "full")
NAMES = tuple(f"{k}_{s}" for k in POLICIES for s in trial.FIT)


def threshold(train):
    _, m, h, p, on = train
    d = np.abs((h - m * p).numpy())
    w = np.broadcast_to(model.inputs.old.data.WEIGHT[None, :, None], d.shape)
    keep = np.broadcast_to(on.numpy(), d.shape)
    values = d[keep]
    order = values.argsort()
    cdf = w[keep][order].cumsum()
    return float(values[order[np.searchsorted(cdf, 0.75 * cdf[-1])]])


def select(d, checks, cut, policy):
    if policy not in POLICIES:
        raise ValueError(policy)
    loc = np.full(d.shape, -1, dtype=np.int16)
    read = np.zeros(d.shape, bool)
    state = np.full(d.shape[:-1], -1, dtype=np.int16)
    active = np.zeros_like(state, bool)
    for t in range(64):
        new = checks[..., t]
        active |= new
        if policy != "retain":
            state[new] = -1
        if t % 8 == 0:
            spent = np.zeros_like(active)
        if policy == "full":
            take = active
        elif policy == "immediate":
            take = new
        else:
            take = (
                active
                & ~spent
                & ((policy == "first") | (d[..., t] >= cut) | (t % 8 == 7))
            )
            spent |= take
        state[take] = t
        loc[..., t] = state
        read[..., t] = take
    assert (loc <= np.arange(64)).all()
    if policy != "full":
        assert read.sum(-1).max() <= 8
    return loc, read


def gather(scores, index):
    # Slot zero is the null read. Unselected scores are never used.
    padded = np.pad(scores, ((0, 0), (0, 0), (0, 0), (1, 0)))
    return np.take_along_axis(padded, index[None] + 1, axis=-1)


def prepare(lock):
    assert model.sha(trial.PATH) == lock
    train, held = trial.load()
    _, m, h, p, on = held
    cut = threshold(train)
    with np.load(trial.PATH) as f:
        scores = f["scores"][:3]
        ref = f["forecast"][:3]
    d = np.abs((h - m * p).numpy())
    with np.load(model.inputs.PATH) as f:
        t = f["test_steps"]
        flips = f["test_flips"]
    checks = np.broadcast_to((t[:, :, None] == np.arange(64)).any(1)[:, None], d.shape)
    rows = []
    cost = []
    omitted = []
    for policy in POLICIES:
        loc, read = select(d, checks, cut, policy)
        current = gather(scores, loc)
        q = trial.project(torch.from_numpy(current), m, h, p, on).numpy()
        rows.append(q)
        cost.append(read.sum(-1))
        omitted.append(((loc < 0) & on.numpy()).sum(-1))
        if policy == "full":
            np.testing.assert_array_equal(q, ref)
        if policy == "immediate":
            np.testing.assert_array_equal(read, checks)
        assert prefix.audit(loc, t, flips)[1] == 0
        assert prefix.audit(np.moveaxis(q, 0, -1), t, flips)[1] < 1e-10
    q = np.concatenate(rows)
    assert q.shape == (len(NAMES), 384, 9, 64)
    assert q.min() >= -1e-12 and q.max() <= 1 + 1e-12
    return {
        "source": np.array(lock),
        "names": np.array(NAMES),
        "cut": np.array(cut),
        "forecast": q,
        "reads": np.stack(cost),
        "unserved": np.stack(omitted),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
