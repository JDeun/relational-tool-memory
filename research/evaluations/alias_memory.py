"""Latent role compatibility is read before the event-specific noise decision."""

import itertools
import math
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(None)
def permutations(n):
    p = torch.tensor(list(itertools.permutations(range(n))))
    ids = {tuple(row): i for i, row in enumerate(p.tolist())}
    previous = [torch.arange(len(p))]
    for i, j in itertools.combinations(range(n), 2):
        q = p.clone()
        q[:, i], q[:, j] = p[:, j], p[:, i]
        previous.append(torch.tensor([ids[tuple(row)] for row in q.tolist()]))
    return F.one_hot(p, n).double().flatten(1).T, torch.stack(previous, 1)


def aggregate(x, r):
    return torch.log(
        (1 - r) * x[..., None] + r * x.mean(-1, keepdim=True)[..., None]
    ).sum(1)


class Binding(nn.Module):
    def __init__(self):
        super().__init__()
        self.noise = nn.Parameter(
            torch.logit(torch.tensor([0.06, 0.38], dtype=torch.float64))
        )
        self.swap = nn.Parameter(
            torch.logit(torch.tensor([0.65, 0.15], dtype=torch.float64))
        )
        self.mix = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.sharp = nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.local = nn.Linear(2, 12, dtype=torch.float64)
        self.read = nn.Linear(2, 12, bias=False, dtype=torch.float64)
        self.out = nn.Linear(12, 2, bias=False, dtype=torch.float64)

    def write(self, old):
        loglike = aggregate(old, self.noise.sigmoid())
        z = self.sharp.exp() * loglike.mean(-1)
        for _ in range(6):
            z = z - z.logsumexp(-1, keepdim=True)
            z = z - z.logsumexp(-2, keepdim=True)
        return loglike, z.softmax(-1)

    def interpret(self, x, memory, mode):
        fraction = x.mean(-1, keepdim=True)
        mass = (x * memory[:, None]).sum(-1, keepdim=True)
        concentration = memory.square().sum(-1, keepdim=True)[
            :, None
        ] - 1 / memory.size(-1)
        state = torch.cat((mass - fraction, concentration.expand_as(fraction)), dim=-1)
        h = self.local(torch.cat((fraction, 1 - fraction), dim=-1))
        g = self.read(state)
        if mode == "inside":
            h = torch.tanh(h + g)
        elif mode == "reverse":
            h = torch.tanh(h - g)
        elif mode == "late":
            h = torch.tanh(h) + g
        elif mode == "off":
            h = torch.tanh(h)
        else:
            raise ValueError(mode)
        rate = torch.sigmoid(self.noise + self.out(h))
        return aggregate(x, rate.unsqueeze(-2))

    def forward(self, old, recent, mode):
        edge, prev = permutations(old.size(-1))
        score, state = self.write(old)
        new = self.interpret(recent, state, mode)
        before = score.movedim(-1, 1).flatten(2) @ edge
        after = new.movedim(-1, 1).flatten(2) @ edge
        keep = F.logsigmoid(-self.swap)[:, None]
        change = F.logsigmoid(self.swap)[:, None] - math.log(prev.shape[1] - 1)
        event = torch.cat((keep, change.expand(-1, prev.shape[1] - 1)), dim=1)
        earlier = (before[:, :, prev] + event[:, None, :]).logsumexp(-1)
        return (F.log_softmax(self.mix, 0)[:, None] + earlier + after).logsumexp(1)

    @torch.no_grad()
    def predict(self, old, recent, mode):
        return (
            self(
                torch.as_tensor(old, dtype=torch.float64),
                torch.as_tensor(recent, dtype=torch.float64),
                mode,
            )
            .softmax(1)
            .numpy()
        )

    def dump(self):
        return {k: v.detach().numpy().tolist() for k, v in self.state_dict().items()}


def fit(seed, old, recent, truth, mode):
    assert len(old) == 12288 and mode in ("inside", "off", "late")
    torch.manual_seed(seed)
    model = Binding()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.018, weight_decay=0.01)
    hist = []
    for start in range(0, len(old), 128):
        b = slice(start, start + 128)
        out = model(
            torch.from_numpy(old[b]).double(),
            torch.from_numpy(recent[b]).double(),
            mode,
        )
        loss = F.cross_entropy(out, torch.from_numpy(truth[b]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        hist.append(loss.item())
    assert np.isfinite(hist).all()
    return model.eval(), hist
