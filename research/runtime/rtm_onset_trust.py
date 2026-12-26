"""Trust a protected forecast, restore the first reply or use new timing evidence."""

import torch


def training_design(x, anchor, first, updated):
    a, p, m = torch.broadcast_tensors(anchor, first, updated)
    if x.shape[:-1] != a.shape or not torch.isfinite(x).all():
        raise ValueError("Invalid trust features")
    return torch.cat((x * (p - a)[..., None], x * (m - a)[..., None]), dim=-1)


class OnsetTrust(torch.nn.Module):
    """A frozen linear head followed by a convex blend of the three forecasts."""

    def __init__(self, beta):
        super().__init__()
        if beta.ndim != 2 or beta.shape[0] != 2 or not torch.isfinite(beta).all():
            raise ValueError("Expected two trust coefficients per feature")
        self.register_buffer("beta", beta.detach().clone())

    def forward(self, x, anchor, first, updated):
        a, p, m = torch.broadcast_tensors(anchor, first, updated)
        if x.shape != (*a.shape, self.beta.shape[1]):
            raise ValueError("Unaligned trust features")
        scores = (x @ self.beta.T).clamp_min(0)
        rates = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1)
        rest = (1 - rates.sum(-1, keepdim=True)).clamp_min(0)
        weights = torch.cat((rest, rates), dim=-1)
        choices = torch.stack([a, p, m], dim=-1)
        if not (
            torch.isfinite(x).all()
            and torch.isfinite(weights).all()
            and (choices >= -1e-10).all()
            and (choices <= 1 + 1e-10).all()
        ):
            raise ValueError("Invalid trust input")
        return (choices * weights).sum(-1), weights
