"""A small tied two-pass neural network and calibrated probabilistic control."""

from itertools import product

import torch
from torch import nn
from torch.nn.functional import logsigmoid, one_hot


def encode(e):
    return tuple(
        torch.as_tensor(x, dtype=torch.long) for x in (e.tags, e.reports, e.audit)
    )


def latent(tags, reports, audit):
    pairs = torch.tensor(list(product(range(3), repeat=2)))
    preferred = one_hot(pairs, 3).float()[None]
    same = (pairs[:, 0] == pairs[:, 1]).float()[None]
    records = one_hot(reports, 4).float()
    return preferred, same, records


def pair_prediction(w, p):
    a, b = p[:, :, 0], p[:, :, 1]
    q = p[:, :, 2:]
    f = (a[..., None] * q).sum(-2)
    g = (b[..., None] * q).sum(-2)
    shared = (a * b)[..., None] * q
    paths = (
        f.unsqueeze(-1) * g.unsqueeze(-2)
        + torch.diag_embed(shared.sum(-2))
        - shared.transpose(-1, -2) @ q
    )
    return (w[:, :, None, None] * paths).sum(1)


def source_logits(records, coeff):
    return (records[:, None] * coeff[:, :, [0, 0, 1, 1, 1, 1], :, None]).sum(-2)


class Direct(nn.Module):
    """Fit a latent-source likelihood. No teacher outcomes for intermediate rows."""

    def __init__(self):
        super().__init__()
        self.confidence = nn.Parameter(torch.tensor([[0.0, 1.0]] * 4))
        self.coupling = nn.Parameter(torch.tensor(0.0))

    def forward(self, tags, reports, audit, mode="direct"):
        preferred, same, records = latent(tags, reports, audit)
        reliability = self.confidence[tags][:, None]
        logit = reliability[..., 0, None] + preferred * (
            reliability[..., 1, None] - reliability[..., 0, None]
        )
        correct = logsigmoid(logit)
        failure = logsigmoid(-logit)
        checks = (audit[:, None] * correct + (1 - audit[:, None]) * failure).sum((2, 3))
        # For any other reported value, the conditional likelihood is (1-p)/3.
        error = failure - 1.0986122886681098
        votes = source_logits(records, correct - error)
        row_mass = votes.logsumexp(-1) + error[:, :, [0, 0, 1, 1, 1, 1]].sum(-1)
        w = (checks + row_mass.sum(-1) + self.coupling * same).softmax(-1)
        return w, votes.softmax(-1), torch.cat((checks, row_mass.flatten(1)), dim=1)


def agreements(records):
    # Fraction of the two peers that agree with this source on each row.
    return ((records * records.sum(2, keepdim=True)).sum(-1) - 1.0) / 2


def reread(similarity, first, mode):
    # Only the learner's two soft intermediate predictions control this second read.
    route = first[:, :, :2].mean(2)
    if mode == "rewire":
        route = route.roll(1, -1)
    if mode in ("uniform", "flat", "erase"):
        route = torch.full_like(route, 0.25)
    return ((route[:, :, :, None] - 0.25) * similarity[:, None, 2:]).sum(2)


class Recurrent(nn.Module):
    """Retain the raw reports, then re-read them via a shared source state."""

    def __init__(self, width=12):
        super().__init__()
        self.width = width
        self.cell = nn.Sequential(
            nn.Linear(9 + width * 2, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.Tanh(),
        )
        self.read = nn.Linear(width, 2)

    def forward(self, tags, reports, audit, mode="recurrent"):
        preferred, same, records = latent(tags, reports, audit)
        n = len(tags)
        sim = agreements(records)
        agree = torch.stack((sim[:, :2].mean(1), sim[:, 2:].mean(1)), 1)
        common = (n, 9, 2, 3)
        feature = torch.cat(
            [
                one_hot(tags, 4).float()[:, None, :, None, :].expand(*common, 4),
                torch.stack(
                    torch.broadcast_tensors(
                        preferred,
                        same[:, :, None, None],
                        audit[:, None].float(),
                        agree[:, None],
                    ),
                    -1,
                ),
            ],
            -1,
        )
        state = torch.zeros(*common, self.width)
        attended = torch.zeros(*common)
        for step in range(2):
            # Source s can send experience across the two tools.
            cross = state.flip(2) if mode != "flat" else torch.zeros_like(state)
            state = self.cell(
                torch.cat((feature, attended[..., None], state, cross), -1)
            )
            trust, score = self.read(state).unbind(-1)
            p = source_logits(records, trust).softmax(-1)
            w = score.sum((2, 3)).softmax(-1)
            if step == 0:
                memory = state
                b = reread(sim, p, mode)
                attended = torch.stack((torch.zeros_like(b), b), 2)
                if mode == "erase":
                    state = torch.zeros_like(state)
        return (
            w,
            p,
            torch.cat((memory.flatten(1), attended.flatten(1), state.flatten(1)), 1),
        )


def vote(reports):
    votes = one_hot(reports, 4).float().sum(2) + 0.25
    return torch.ones(len(votes), 1), votes[:, None] / 4, votes.flatten(1)


class EvidenceWrite(nn.Module):
    """Analytic internal update. The planner is allowed the same calculation."""

    def forward(self, weights, rows, action, answer):
        used = action >= 0
        ix = torch.where(used)[0]
        slots = rows.clone()
        w = weights.clone()
        if len(ix):
            seen = answer[ix]
            likelihood = slots[ix, :, action[ix], seen]
            w[ix] = torch.nn.functional.normalize(
                weights[ix] * likelihood, p=1, dim=1, eps=1e-30
            )
            slots[ix, :, action[ix], :] = one_hot(seen, 4)[:, None, :].to(slots)
        state = torch.cat((w, slots.flatten(1)), dim=1)
        return pair_prediction(w, slots), state
