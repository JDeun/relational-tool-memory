"""Keep all three evidence streams. Reward correct changes after a ledger repair."""

import rtm_repair_memopick_layer as prior
import torch
from torch import nn

legacy, LIMIT = prior.legacy, prior.LIMIT
PATHS = ("internal", "unranked", "external", "direct", "constant", "previous", "wide")
MASKS = ((1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1))


def objective(logits, mass, ranked=True):
    if (
        logits.shape != mass.shape
        or logits.ndim != 2
        or logits.shape[1] != 2
        or len(logits) % 8
    ):
        raise ValueError("Missing candidate displays")
    # Each consecutive pair reverses the displayed candidates. The first
    # display carries half the total mass but the same class probabilities.
    gap = (logits[:, 0] - logits[:, 1]).reshape(-1, 2)
    m = (gap[:, 0] - gap[:, 1]) / 2
    label = mass[::2]
    pair = torch.stack([m / 2, -m / 2], -1)
    ce = -(pair.log_softmax(-1) * label).sum() / label.sum()
    if not ranked:
        return ce
    grid = m.reshape(-1, 2, 2)
    # Fix the older record, then fix the check. Truth 0 favors positive margins.
    gain = torch.stack(
        [
            (1 - 2 * t) * (grid[:, t, t] - grid[:, i, j])
            for t in range(2)
            for i, j in ((1 - t, t), (t, 1 - t))
        ],
        1,
    )
    return ce + 0.5 * (0.5 - gain).relu().mean()


class Reader(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        if mode not in PATHS or mode == "previous":
            raise ValueError("Unrecognized readout")
        self.mode = mode
        if mode in ("direct", "wide"):
            rank = 8 if mode == "direct" else (8 * (57 + 2 * width)) // 58
            self.head = nn.Sequential(
                nn.Linear(57, rank, bias=False),
                nn.Tanh(),
                nn.Linear(rank, 1, bias=False),
            )
        else:
            self.head = legacy.Adapter(57, width)

    def forward(self, tail, rec, keys, channel=None):
        if keys.shape[1:] != (3, 19):
            raise ValueError("Expected 3 x 19 features")
        if channel is not None:
            if channel not in range(4):
                raise ValueError("Unknown knockout")
            keys = keys * keys.new_tensor(MASKS[channel])[:, None]
        x = keys.flatten(1)
        if self.mode in ("direct", "wide"):
            score = self.head(x)
            return torch.cat((score, -score), -1), None, None
        h = rec["h"]
        state = torch.ones_like(h) if self.mode == "constant" else h
        step = self.head(x / 32, state)
        relative = LIMIT * torch.tanh(step / LIMIT)
        if self.mode == "external":
            # Match the frozen MLP calls. No gradient through its input is needed here.
            base = tail.replay(h, rec["skip"], rec["aux"])
            delta = legacy.rms(base) * relative
            final = base + delta
        else:
            delta = legacy.rms(h) * relative
            final = tail.replay(h + delta, rec["skip"], rec["aux"])
        return tail.project(final), delta, None


def fit(tail, rec, keys, mass, path):
    if keys.shape != (1024, 3, 19) or mass.shape != (1024, 2) or len(rec["h"]) != 1024:
        raise ValueError("Invalid development set")
    if (
        not (mass >= 0).all()
        or abs(mass.sum() - 256) > 0.001
        or not torch.equal(mass[::2], mass[1::2].flip(1))
    ):
        raise ValueError("Invalid weights")
    if path == "previous":
        return prior.fit(tail, rec, keys, mass, "internal")
    torch.manual_seed(784001)
    net = Reader(tail.width, path).to(keys.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.01, foreach=False)
    losses = []
    with torch.enable_grad():
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            logits, _, _ = net(tail, rec, keys)
            loss = objective(logits, mass, path != "unranked")
            loss.backward()
            opt.step()
            losses.append(loss.detach())
    return net.eval().requires_grad_(False), torch.stack(losses)
