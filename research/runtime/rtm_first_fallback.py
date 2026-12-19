"""A reversible trust decision between a checked forecast and the first response."""

import torch


def cues(anchor, first, long, short):
    a, p, u, v = torch.broadcast_tensors(anchor, first, long, short)
    if not all(((z >= -1e-10) & (z <= 1 + 1e-10)).all() for z in (a, p, u, v)):
        raise ValueError("Invalid probability")
    direction = (a - p).sign()
    return torch.stack(
        (
            (20 * (a - p).abs()).tanh(),
            direction * (20 * (u - p)).tanh(),
            direction * (20 * (v - p)).tanh(),
            (20 * (u - v).abs()).tanh(),
        ),
        -1,
    )


def features(raw, extra, context):
    if (
        raw.shape[-1] != 54
        or extra.shape != raw.shape
        or context.shape != (*raw.shape[:-1], 4)
    ):
        raise ValueError("Mismatched fallback inputs")
    if not torch.equal(raw[..., :6], extra[..., :6]):
        raise ValueError("Common inputs changed")
    return torch.cat((raw, context, extra[..., 6:]), -1)


class FirstFallback(torch.nn.Module):
    def __init__(self, beta):
        super().__init__()
        if (
            beta.shape != (106,)
            or not beta.is_floating_point()
            or not torch.isfinite(beta).all()
        ):
            raise ValueError("Invalid gate")
        self.register_buffer("beta", beta.detach().clone())

    def forward(self, anchor, first, x):
        if x.shape != (*anchor.shape, 106) or not torch.isfinite(x).all():
            raise ValueError("Invalid design")
        rate = (x @ self.beta).clamp(0, 1)
        pred = torch.lerp(anchor, first, rate)
        if not (
            (pred >= torch.minimum(anchor, first))
            & (pred <= torch.maximum(anchor, first))
        ).all():
            raise ValueError("Forecast outside hull")
        return pred, rate
