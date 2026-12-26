"""Read a retained experience and its verified counterpart without overwriting either."""

import torch


class PairedRevision(torch.nn.Module):
    """Brier residual head over two response innovations and one prior shift.

    The last two axes of the coefficients are feature and output. Each output
    gives a separately fitted variant. The caller supplies the already observed
    current writes, never a future refresh or an outcome label.
    """

    @staticmethod
    def common(p, lag, evidence, refreshed, distance):
        if any(a.shape != p.shape for a in (lag, evidence, refreshed, distance)):
            raise ValueError("Mismatched prefix")
        if not (
            torch.isfinite(evidence).all()
            and torch.isfinite(lag).all()
            and (lag >= 0).all()
            and ((refreshed == 0) | (refreshed == 1)).all()
            and ((distance >= 0) & (distance <= 1)).all()
        ):
            raise ValueError("Invalid evidence or missing reply")
        return torch.stack(
            (
                torch.ones_like(p),
                (2 * p - 1).abs(),
                (lag.to(p) / 8).tanh(),
                (evidence.to(p) / 2).tanh(),
                refreshed.to(p),
                distance.to(p),
            ),
            -1,
        )

    @staticmethod
    def innovations(p, u, b, v):
        if not p.is_floating_point() or any(
            z.shape != p.shape
            or z.dtype != p.dtype
            or not ((z >= -1e-10) & (z <= 1 + 1e-10)).all()
            for z in (p, u, b, v)
        ):
            raise ValueError("Expected aligned binary forecasts")
        return torch.stack((u - p, v - b, b - p), -1)

    @staticmethod
    def design(common, contrasts, original, revised):
        if (
            original.shape != revised.shape
            or original.shape[-1] not in (2, 16)
            or original.shape[:-1] != common.shape[:-1]
            or common.shape[-1] != 6
            or contrasts.shape != (*common.shape[:-1], 3)
        ):
            raise ValueError("Unexpected paired read")
        if not all(
            torch.isfinite(x).all() for x in (common, contrasts, original, revised)
        ):
            raise ValueError("Nonfinite input")
        old, new = original.tanh(), revised.tanh()
        features = torch.cat((common, old, new, ((new - old) * 100).tanh()), -1)
        return (contrasts.unsqueeze(-1) * features.unsqueeze(-2)).flatten(-2)

    def __init__(self, coefficients):
        super().__init__()
        if (
            coefficients.ndim != 2
            or coefficients.shape[0] not in (36, 162)
            or not coefficients.is_floating_point()
            or not torch.isfinite(coefficients).all()
        ):
            raise ValueError("Invalid coefficient matrix")
        self.register_buffer("coefficients", coefficients.detach().clone())

    def forward(self, base, x):
        if (
            x.shape != (*base.shape, self.coefficients.shape[0])
            or not torch.isfinite(x).all()
            or not ((base >= 0) & (base <= 1)).all()
        ):
            raise ValueError("Invalid forecast or design")
        return (base.unsqueeze(-1) + x @ self.coefficients).clamp(0, 1)
