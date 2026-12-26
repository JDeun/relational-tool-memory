"""R1103–05. Differentiate exactly through persistent cause scores on short blocks."""

import numpy as np
import rtm_cause_mixture_fit as base
import torch

LENGTH = 16
DIGEST = "a381b3db3ece69751afcfb39aa221bca41df7d09fbd432dfb9db48bb540e9d81"


def intervals(signals, table, *, stop_past=False):
    # Independent of the actual training target. Index zero means no active span.
    s = signals.double()
    n = s.shape[1]
    assert s.shape == (len(s), n, 3)
    delta = (s[..., 1:] - s[..., :1]).transpose(1, 2)
    sums = torch.nn.functional.pad(delta.cumsum(-1), (1, 0))
    i, j = torch.triu_indices(n, n, device=s.device)
    logits = torch.nn.functional.pad(
        (sums[:, :, j + 1] - sums[:, :, i]).flatten(1), (1, 0)
    )
    assert table.shape == (len(s), n, logits.shape[1], 2)
    # A prefix must never use later writes, even for numerical scaling.
    allowed = table.sum(-1) > 0
    x = logits[:, None, :].masked_fill(~allowed, -torch.inf)
    if stop_past:
        # All spans ending now receive just the current score derivative.
        # Empty or completed spans have no derivative. The forward values
        # (including the prefix-specific normalizer) stay identical.
        instant = delta - delta.detach()
        ends = torch.arange(n, device=s.device)[:, None] == j[None, :]
        change = (instant.transpose(1, 2)[..., None] * ends[:, None, :]).flatten(2)
        x = x.detach() + torch.nn.functional.pad(change, (1, 0))
    weights = (x - x.amax(-1, keepdim=True).detach()).exp()
    joint = (weights[..., None] * table).sum(-2)
    return joint[..., 1] / joint.sum(-1)


def load(path, device):
    with np.load(path, allow_pickle=False) as doc:
        table = torch.tensor(doc["table"], device=device, dtype=torch.float64)
        indices = torch.tensor(doc["indices"], device=device, dtype=torch.long)
    assert table.shape == (128, 16, 273, 2) and indices.shape == (128, 16)
    assert table.isfinite().all() and table.min() >= 0
    torch.testing.assert_close(
        table.sum((-1, -2)), torch.ones_like(table[:, :, 0, 0]), rtol=0, atol=1e-10
    )
    assert (indices[:, 1:] - indices[:, :-1] == 1).all()
    assert (indices[:, 0] % 16 == 0).all()
    assert torch.equal(
        (indices[:, 0] // 64).sort().values, torch.arange(128, device=device)
    )
    return table, indices


def train(data, fn, device, table, indices, *, single=False, stop_past=False):
    assert not (single and stop_past)
    rows = data["sets"][:4]
    assert [s["version"] for s in rows] == [803, 806, 820, 825]
    prev, now = base.inputs(rows, device)
    labels = torch.tensor(
        [r["y"] for r in rows], device=device, dtype=torch.float64
    ).flatten()
    assert len(labels) == 8192 and table.shape[:2] == indices.shape
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    history = []
    for docs, idx in zip(table.split(2), indices.split(2), strict=True):
        opt.zero_grad(set_to_none=True)
        steps = idx.flatten()
        m, d = base.rotate(prev[steps], now[steps])
        scores = fn(m, d, w).reshape(2, LENGTH, 3)
        if single:
            p = base.mixture(now[steps], scores.reshape(-1, 3)).reshape(2, LENGTH)
        else:
            p = intervals(scores, docs, stop_past=stop_past)
        loss = (p - labels[idx]).square().mean()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        history.append(float(loss.detach()))
    assert len(history) == 64 and w.isfinite().all() and w.norm() > 0
    return w.detach(), history
