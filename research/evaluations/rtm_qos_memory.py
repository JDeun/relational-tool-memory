"""Small learned relation writer with temporal evidence and explicit probe choice."""

import warnings

import numpy as np
import torch
from torch import nn


def median(x, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def association(h):
    # Each service uses its own available mean. Missing rows have zero deviations.
    valid = np.isfinite(h)
    count = valid.sum(1)
    centered = np.where(
        valid,
        h - np.nansum(h, axis=1)[:, None, :] / np.maximum(count, 1)[:, None, :],
        0.0,
    )
    denom = np.linalg.norm(centered, axis=1, keepdims=True)
    z = centered / np.maximum(denom, 1e-8)
    return z[:, :, :4].transpose(0, 2, 1) @ z[:, :, 4:]


def features(h, minimum=9):
    h = np.asarray(h, dtype=np.float64)
    valid = np.isfinite(h)
    if h.shape[1:] != (12, 12) or (valid.sum(1) < minimum).any():
        raise ValueError("bad past inputs")
    base = median(h, 1)
    scale = np.clip(np.nanstd(h, axis=1), 0.03, 2.0)
    z = np.clip((h - base[:, None, :]) / scale[:, None, :], -4, 4)
    last = np.take_along_axis(z, (11 - valid[:, ::-1].argmax(1))[:, None, :], axis=1)[
        :, 0, :
    ]
    own = np.stack(
        (
            last,
            np.nan_to_num(median(z[:, -3:], 1)),
            median(z[:, 6:], 1),
            median(z[:, :6], 1),
            np.nanmean(z, 1),
            np.log(scale),
            valid.mean(1),
            np.nanmean(abs(z[:, -4:]), 1),
        ),
        axis=-1,
    )[:, :4, :]
    whole = association(h)
    old = association(h[:, :6, :])
    new = association(h[:, 6:, :])
    overlap = valid[:, :, :4].astype(float).transpose(0, 2, 1) @ valid[:, :, 4:] / 12
    edge = np.stack((whole, old, new, abs(new - old), old * new, overlap), axis=-1)
    return {"base": base, "scale": scale, "own": own, "edge": edge}


def recent_individual(h, state):
    # Six recent slots include >=3 measurements. Duplicating the block preserves
    # means, medians, valid ratios and population deviations. It also keeps
    # the last 3 and last 4 measurements unchanged.
    recent = np.tile(h[:, 6:], (1, 2, 1))
    short = features(recent, minimum=6)
    return {
        "base": np.concatenate((short["base"][:, :4], state["base"][:, 4:]), axis=1),
        "scale": np.concatenate((short["scale"][:, :4], state["scale"][:, 4:]), axis=1),
        "own": short["own"],
        "edge": state["edge"],
    }


def tensor(data):
    return {k: torch.as_tensor(v, dtype=torch.float64) for k, v in data.items()}


class Memory(nn.Module):
    def __init__(self, mode="inside"):
        super().__init__()
        if mode not in ("inside", "removed", "late", "flat", "short", "unsplit"):
            raise ValueError(mode)
        self.mode = mode
        self.write = nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 1))
        self.read = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 1))
        self.amplitude = nn.Parameter(torch.tensor(0.5))
        self.double()

    def relation(self, state, ablation="normal"):
        edge = state["edge"]
        if self.mode == "unsplit":
            edge = edge.clone()
            edge[..., 1:5] = 0.0
        trust = self.write(edge).squeeze(-1).sigmoid()
        if self.mode == "flat":
            trust = torch.full_like(trust, 0.5)
        weights = trust * edge[..., 0]
        if self.mode == "removed" or ablation == "erase":
            weights = weights * 0.0
        elif ablation == "reverse":
            weights = -weights
        elif ablation != "normal":
            raise ValueError(ablation)
        return weights, trust

    def choose(self, state):
        weights, _ = self.relation(state)
        effect = weights * state["scale"][:, :4, None]
        score = (effect[:, ::2] - effect[:, 1::2]).abs().sum(1)
        return (
            torch.argsort(score, dim=1, descending=True, stable=True)[:, :2]
            .sort(1)
            .values
        )

    def forward(self, state, indices, observed, ablation="normal"):
        weights, _ = self.relation(state, ablation)
        mu, scale = state["base"], state["scale"]
        valid = torch.isfinite(observed)
        z = torch.where(
            valid,
            (observed - torch.gather(mu[:, 4:], 1, indices))
            / torch.gather(scale[:, 4:], 1, indices),
            0.0,
        ).clamp(-4.0, 4.0)
        current = z.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
        w = weights.gather(2, indices[:, None, :].expand(-1, 4, -1)) * valid[:, None, :]
        msg = (w * z[:, None, :]).sum(2) / (1.0 + w.abs().sum(2))
        evidence = torch.stack(
            (msg, w.abs().sum(2), (w * z[:, None, :]).abs().sum(2)), dim=2
        )
        if self.mode == "late":
            evidence = evidence * 0
        data = torch.cat(
            (state["own"], current[:, None, :].expand(-1, 4, -1), evidence), dim=2
        )
        change = self.read(data).squeeze(-1) + self.amplitude * msg
        return mu[:, :4] + scale[:, :4] * change


def coefficients(net):
    return {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}


def train(state, targets, candidates, direct, seed, mode, steps=240):
    torch.manual_seed(seed)
    model = Memory(mode)
    opt = torch.optim.Adam(model.parameters(), lr=0.006)
    gen = np.random.default_rng(seed + 100)
    n = len(targets)
    logs = []
    for step in range(steps):
        ids = gen.integers(n, size=128)
        chunk = {k: v[ids] for k, v in state.items()}
        if step % 2:
            pick = torch.as_tensor(direct[ids], dtype=torch.long)
        else:
            pick = torch.as_tensor(
                gen.random((len(ids), 8)).argsort(1)[:, :2], dtype=torch.long
            )
        obs = torch.gather(candidates[ids], 1, pick)
        prediction = model(chunk, pick, obs)
        actual = targets[ids]
        mask = torch.isfinite(actual)
        true = torch.where(mask, actual, chunk["base"][:, :4])
        norm = chunk["scale"][:, :4]
        err = (prediction - true) / norm
        mag = torch.nn.functional.smooth_l1_loss(
            err.clamp(-8, 8), torch.zeros_like(err), reduction="none"
        )
        c = (true[:, ::2] - true[:, 1::2]).sign()
        usable = mask[:, ::2] & mask[:, 1::2] & (c != 0)
        diff = (prediction[:, ::2] - prediction[:, 1::2]) / (
            0.5 * (norm[:, ::2] + norm[:, 1::2])
        )
        order = torch.nn.functional.softplus(-c * diff)
        loss = (mag * mask).sum() / mask.sum().clamp_min(1) + (
            order * usable
        ).sum() / usable.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        logs.append(float(loss.detach()))
    if not np.isfinite(logs).all():
        raise ValueError("training diverged")
    return model.eval().requires_grad_(False), np.array(logs)
