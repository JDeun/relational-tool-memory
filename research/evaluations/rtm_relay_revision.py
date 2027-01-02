"""Single pass, a source change likelihood and post-observation relational writing."""

import torch
from rtm_relay_models import (
    Direct,
    Recurrent,
    agreements,
    latent,
    pair_prediction,
    source_logits,
)
from torch import nn
from torch.nn.functional import logsigmoid, one_hot


class Once(Recurrent):
    """Exactly one source block with the same initialization as the tied model."""

    def forward(self, tags, reports, audit, mode="once"):
        pref, same, rows = latent(tags, reports, audit)
        sim = agreements(rows)
        agree = torch.stack((sim[:, :2].mean(1), sim[:, 2:].mean(1)), 1)
        shape = (len(tags), 9, 2, 3)
        features = torch.cat(
            (
                one_hot(tags, 4).float()[:, None, :, None, :].expand(*shape, 4),
                torch.stack(
                    torch.broadcast_tensors(
                        pref,
                        same[:, :, None, None],
                        audit[:, None].float(),
                        agree[:, None],
                    ),
                    -1,
                ),
                torch.zeros(*shape, 1 + 2 * self.width),
            ),
            -1,
        )
        state = self.cell(features)
        trust, score = self.read(state).unbind(-1)
        return (
            score.sum((2, 3)).softmax(-1),
            source_logits(rows, trust).softmax(-1),
            state.flatten(1),
        )


class Shift(Direct):
    """Learn the prior probability that both historical source roles were different."""

    def __init__(self):
        super().__init__()
        self.log_odds = nn.Parameter(torch.tensor(0.0))

    def forward(self, tags, reports, audit, mode="shift"):
        preferred, same, rows = latent(tags, reports, audit)
        logits = self.confidence[tags][:, None]

        def likelihood(pref):
            z = logits[..., 0, None] + pref * (
                logits[..., 1, None] - logits[..., 0, None]
            )
            yes = logsigmoid(z)
            no = logsigmoid(-z)
            return (audit[:, None] * yes + (1 - audit[:, None]) * no).sum(-1), yes, no

        stable, correct, failure = likelihood(preferred)
        changed = (
            torch.logaddexp(*[likelihood(preferred.roll(i, -1))[0] for i in (1, 2)])
            - 0.6931471805599453
        )
        checks = torch.logaddexp(
            stable.sum(-1) + logsigmoid(-self.log_odds),
            changed.sum(-1) + logsigmoid(self.log_odds),
        )
        wrong = failure - 1.0986122886681098
        votes = source_logits(rows, correct - wrong)
        mass = votes.logsumexp(-1) + wrong[:, :, [0, 0, 1, 1, 1, 1]].sum(-1)
        w = (checks + mass.sum(-1) + self.coupling * same).softmax(-1)
        return w, votes.softmax(-1), torch.cat((checks, mass.flatten(1)), dim=1)


class Revision(Recurrent):
    def __init__(self):
        super().__init__()
        self.amend = nn.Sequential(
            nn.Linear(self.width + 4, 12), nn.SiLU(), nn.Linear(12, 2)
        )
        nn.init.zeros_(self.amend[-1].weight)
        nn.init.zeros_(self.amend[-1].bias)

    def residual(self, x, state, action, answer, mode):
        n = len(action)
        _, reports, audit = x
        hit = (reports[torch.arange(n), action] == answer[:, None]).float()
        if mode == "misbind":
            hit = hit.roll(1, -1)
        local = one_hot((action >= 2).long(), 2).float()[:, None, :, None]
        slots = state[:, -9 * 2 * 3 * self.width :].reshape(n, 9, 2, 3, self.width)
        features = torch.stack(
            torch.broadcast_tensors(
                hit[:, None, None],
                audit[:, None].float(),
                local,
                hit[:, None, None].mean(-1, keepdim=True),
            ),
            -1,
        )
        update = self.amend(torch.cat((slots, features.expand(-1, 9, -1, -1, -1)), -1))
        delta, importance = update.unbind(-1)
        return importance.sum((2, 3)), source_logits(one_hot(reports, 4).float(), delta)


def write(model, mode, x, prior, action, answer):
    # Only called for rows actually observed. Leave unobserved episodes untouched.
    assert torch.all((action >= 0) & (action < 6)) and torch.all(
        (answer >= 0) & (answer < 4)
    )
    weights, rows, slots = prior
    idx = torch.arange(len(action))
    likelihood = rows[idx, :, action, answer]
    posterior = (weights * likelihood).clamp_min(1e-24).log()
    if isinstance(model, Revision) and mode != "mute":
        delta, extra = model.residual(x, slots, action, answer, mode)
        posterior = posterior + delta
        rows = (rows.clamp_min(1e-24).log() + extra).softmax(-1)
    w = posterior.softmax(-1)
    q = rows.clone()
    q[idx, :, action] = one_hot(answer, 4).to(q)[:, None]
    return pair_prediction(w, q), torch.cat((w, q.flatten(1)), 1)
