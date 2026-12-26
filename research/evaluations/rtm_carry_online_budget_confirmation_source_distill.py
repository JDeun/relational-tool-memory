"""R5632. Train the R5629 recurrence on a six-hypothesis teacher fitted in-fold."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_recurrent as recurrent
import torch
from torch.nn import functional as F


def targets(i, data):
    """Return fitted segment rates and soft labels in high/none/first/second order."""
    if i not in (0, 1, 2):
        raise ValueError("Unknown training seed")
    m, t, timing, current = (
        data["train_" + key][i] for key in ("m", "counts", "timing", "current")
    )
    if (
        m.shape != (96, 32)
        or t.shape != (*m.shape, 3)
        or timing.shape != m.shape
        or current.shape != m.shape
        or any(x.dtype.kind not in "iu" for x in (m, t, timing, current))
        or not np.isin(m, (8, 12, 24)).all()
        or not np.isin(timing, (0, 1, 2)).all()
        or not np.isin(current, (0, 1)).all()
        or not ((t >= 0) & (t <= m[..., None])).all()
    ):
        raise ValueError("Invalid training stream")
    # Same pooled per-block estimator as R5631, without loading its evaluation grid.
    paths = np.arange(2)[None, :, None] ^ (np.arange(3) < np.arange(3)[:, None, None])
    observed = paths[timing, current]
    lengths = np.broadcast_to(m[..., None], t.shape)
    q = np.array(
        [
            (t[observed == c].sum() + 0.5) / (lengths[observed == c].sum() + 1)
            for c in (0, 1)
        ]
    )
    # Priors on timing are 1/2, 1/4, 1/4. The current type has a uniform prior.
    # Binomial coefficients are identical across paths for each observed record.
    ratio = t * np.log(q[1] / q[0]) + (lengths - t) * np.log((1 - q[1]) / (1 - q[0]))
    z = (ratio @ paths.reshape(6, 3).T).reshape(*m.shape, 3, 2)
    z[..., 0, :] += np.log(2)
    joint = np.exp(z - z.max(axis=(-2, -1), keepdims=True))
    joint /= joint.sum(axis=(-2, -1), keepdims=True)
    high = joint[..., 1].sum(-1, keepdims=True)
    return q, np.concatenate((high, joint.sum(-1)), axis=-1)


def fit(live, kind, i, data):
    """Match R5629's 96 ordered updates, replacing only the two training targets."""
    if kind not in recurrent.TRAIN:
        raise ValueError("Only trained arms have their own fitted parameters")
    _, probs = targets(i, data)
    target = torch.from_numpy(probs)
    m, t = (torch.from_numpy(data["train_" + key][i]).long() for key in ("m", "counts"))
    p = recurrent.init(i)
    opt = torch.optim.Adam(p, lr=0.01)
    history = []
    for j in range(96):
        opt.zero_grad(set_to_none=True)
        state = recurrent.start(32)
        for b in range(3):
            x = recurrent.features(m[j], t[j, :, b], b)
            state, _ = recurrent.advance(live, p, kind, state, x)
        logits = state @ p[3] + p[4]
        risk = F.binary_cross_entropy_with_logits(logits[:, 0], target[j, :, 0])
        timing = F.cross_entropy(logits[:, 1:], target[j, :, 1:])
        (risk + timing).backward()
        norm = torch.nn.utils.clip_grad_norm_(p, 1, error_if_nonfinite=True)
        history.append([float(risk.detach()), float(timing.detach()), float(norm)])
        opt.step()
    return [a.detach() for a in p], np.array(history)
