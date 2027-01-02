"""A differentiable update over six possible relations and their suspended copies."""

import numpy as np
import torch
from torch import nn


def evidence():
    # Marginalize the random orientation before raising the likelihood to beta.
    tables = []
    for grid in (np.arange(3, 13) / 100, np.arange(32, 51) / 100, np.array([0.5])):
        a, b = np.indices((9, 9))[..., None]
        p = (1 - grid) ** a * grid**b
        tables.append(
            ((p + p.transpose(1, 0, 2)).mean(-1) / 2, (2 * grid * (1 - grid)).mean())
        )
    return (
        torch.tensor(np.stack([v[0] for v in tables], -1)),
        torch.tensor([v[1] for v in tables], dtype=torch.float64),
    )


class Transition(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_active = nn.Parameter(
            torch.tensor([0.92, 0.025, 0.02, 0.035], dtype=torch.float64).log()
        )
        self.log_return = nn.Parameter(torch.tensor(0.15, dtype=torch.float64).logit())
        self.log_power = nn.Parameter(torch.zeros((), dtype=torch.float64))
        likelihood, disagreement = evidence()
        self.register_buffer("likelihood", likelihood, persistent=False)
        self.register_buffer("disagreement", disagreement, persistent=False)

    def dynamics(self):
        return torch.cat(
            [
                self.log_active.softmax(0),
                self.log_return.sigmoid()[None],
                2 * self.log_power.sigmoid()[None],
            ]
        )

    def forward(self, x, forget=False, *, hide=None):
        retain, flip, move, sleep, wake, power = self.dynamics().unbind()
        old = x[:, 75:].reshape(-1, 23, 6).long()
        a, b, valid = old[..., 3:].unbind(-1)
        prob = self.likelihood[a, b].pow(power)
        match = old[..., :3, None] == torch.arange(2)
        likelihood = torch.where(match.flatten(-2), prob[..., 0:1], prob[..., 1:2])
        identity = torch.eye(6, dtype=prob.dtype)
        reverse = identity[torch.arange(6) ^ 1]
        route = (
            identity * retain + reverse * flip + (1 - identity - reverse) * (move / 4)
        )
        back = identity if not forget else torch.full_like(identity, 1 / 6)
        matrix = torch.cat(
            [
                torch.cat([route, identity * sleep], 1),
                torch.cat([back * wake, (1 - wake) * identity], 1),
            ]
        )
        current = prob.new_zeros(len(x), 12)
        current[:, :6] = 1 / 6
        weight = torch.cat((likelihood, prob[..., 2:].expand(-1, -1, 6)), -1)
        for t in range(23):
            posterior = current * weight[:, t]
            updated = (posterior / posterior.sum(-1, keepdim=True)) @ matrix
            current = torch.where(valid[:, t, None].bool(), updated, current)
        active, dormant = current.chunk(2, dim=1)
        # Reproduce the original combined control by default.
        if hide is None:
            hide = forget
        if hide:
            dormant = dormant.mean(1, keepdim=True).expand_as(dormant)
            current = torch.cat([active, dormant], 1)
        slot = 2 * torch.arange(3) + x[:, 72:75].long()
        index = torch.stack([slot, slot ^ 1], -1).flatten(1)
        awake = active.gather(1, index)
        quiet = dormant.gather(1, index)
        hit = awake[:, ::2].sum(1)
        mass = quiet.sum(1)
        support = quiet[:, ::2].sum(1)
        entropy = -(current * current.clamp_min(1e-15).log()).sum(1) / np.log(12)
        rel = torch.cat(
            [awake, quiet, torch.stack([hit, mass, support, entropy], 1)], 1
        )
        s, w, u = self.disagreement.unbind()
        direct = hit * s + (1 - mass - hit) * w + mass * u
        return torch.cat([x[:, :36], rel.float()], 1), direct, current


class Learner(nn.Module):
    def __init__(self, readout=None):
        super().__init__()
        self.memory = Transition()
        self.readout = readout

    def forward(self, x):
        value, direct, _ = self.memory(x)
        if self.readout is None:
            return torch.logit(direct).float()
        return self.readout(value).flatten()
