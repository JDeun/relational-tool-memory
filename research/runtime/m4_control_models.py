from itertools import combinations

import torch


STEPS = 128
STATES = 512
CLASSES = 5
METHODS = ("additive", "unit_pair", "all_pairs")


def state_index(x):
    assert len(x) == 9 and all(type(value) is int and value in (2, 3) for value in x)
    return sum((value - 2) << (8 - i) for i, value in enumerate(x))


def features():
    binary = torch.arange(STATES).unsqueeze(1) >> torch.arange(8, -1, -1)
    signs = (2 * (binary & 1) - 1).to(torch.float64)
    pairs = list(combinations(range(9), 2))
    cross = torch.stack([signs[:, i] * signs[:, j] for i, j in pairs], dim=1)
    dense = torch.cat((torch.ones((STATES, 1), dtype=torch.float64), signs, cross), dim=1)
    active = {"additive": list(range(10)), "unit_pair": [*range(10), 10 + pairs.index((1, 2))], "all_pairs": list(range(46))}
    mask = torch.tensor([[i in active[name] for i in range(46)] for name in METHODS], dtype=torch.float64)
    assert dense.shape == (STATES, 46)
    return dense.unsqueeze(0) * mask.unsqueeze(1)


def fit(design, rows):
    known = rows[:, :CLASSES]
    counts = known.sum(dim=0) + 1
    prior = 0.01 + 0.95 * counts / counts.sum()
    observed = known.sum()
    assert observed > 0
    weights = rows.new_zeros((len(design), design.shape[-1], CLASSES), requires_grad=True)

    def predictions():
        return 0.99 * (design @ weights + prior.log()).softmax(dim=-1) + 0.01 * prior

    for _ in range(STEPS):
        forecast = predictions()
        loss = -(known * forecast.log()).sum(dim=(1, 2)) / observed
        loss += 1e-4 * weights.square().mean(dim=(1, 2)) / 2
        loss.sum().backward()
        with torch.no_grad():
            assert torch.isfinite(weights.grad).all()
            weights.sub_(0.5 * weights.grad).clamp_(-5, 5)
            weights.grad = None
    return torch.cat((prior.expand(1, STATES, CLASSES), predictions().detach()), dim=0)
