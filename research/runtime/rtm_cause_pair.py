"""Order-antisymmetric matching of a pair of experience records to a shared relation."""

import torch

NAMES = ("hidden", "preMLP", "coefficients", "write", "cause", "bilinear", "neutral")
WIDTHS = (16, 16, 16, 16, 3, 24)


def difference(first, second):
    """Each side consists solely of its 16 tanh inputs and four 16-value tanh reads."""
    if len(first) != 5 or len(second) != 5:
        raise ValueError("Expected records and four reads")
    shape = first[0].shape
    if shape[-1] != 16 or any(x.shape != shape for x in (*first, *second)):
        raise ValueError("Mismatched reads")
    a, b = first[0], second[0]
    if not torch.equal(a[..., :4], b[..., :4]) or not torch.equal(
        a[..., 7:], b[..., 7:]
    ):
        raise ValueError("Only the cause vector may vary")
    delta = a[..., 4:7] - b[..., 4:7]
    cross = (delta.unsqueeze(-1) * a[..., None, 8:]).flatten(-2)
    return (*(u - v for u, v in zip(first[1:], second[1:], strict=True)), delta, cross)


def match(features, beta):
    if len(features) != len(WIDTHS) or len(beta) != len(features):
        raise ValueError("One weight vector per view required")
    ps = []
    for x, b, d in zip(features, beta, WIDTHS, strict=True):
        if b.shape != (d,) or x.shape[-1] != d:
            raise ValueError("Mismatched selector width")
        ps.append((0.5 + x @ b).clamp(0, 1))
    out = torch.stack([*ps, torch.full_like(ps[0], 0.5)])
    if not torch.isfinite(out).all():
        raise ValueError("Invalid selection probability")
    return out
