"""Two independent signed paths from a source to an unobserved context."""

import torch
from torch import nn


class SignedMemory(nn.Module):
    """Aggregate six verified edges without using the current report.

    Each row contains two length-three paths sharing only their query endpoints.
    Source IDs and context IDs occupy separate namespaces. Signs indicate
    agreement (+1) or reversal (-1) between a report and its verified outcome.
    """

    def __init__(self, learned=False):
        super().__init__()
        self.learned = learned
        if learned:
            self.positive = nn.Parameter(torch.tensor(0.6))
            self.negative = nn.Parameter(torch.tensor(-0.6))

    def forward(self, source, context, sign, query):
        """Return [path mean, path product] for each [source, context] query."""
        if (
            source.ndim != 2
            or source.shape[1] != 6
            or context.shape != source.shape
            or sign.shape != source.shape
            or query.shape != (len(source), 2)
        ):
            raise ValueError("Expected three [B,6] edge tensors and [B,2] queries")
        if (
            source.dtype != context.dtype
            or source.dtype != query.dtype
            or source.dtype == torch.bool
            or source.is_complex()
            or not sign.is_floating_point()
            or any(x.device != source.device for x in (context, sign, query))
        ):
            raise ValueError(
                "Use a shared ID dtype, floating signs and a common device"
            )
        if source.is_floating_point() and not all(
            torch.isfinite(x).all() for x in (source, context, query)
        ):
            raise ValueError("IDs must be finite")
        if not (sign.abs() == 1).all():
            raise ValueError("Expected verified signs of +1 or -1")

        left = source == query[:, :1]
        right = context == query[:, 1:]
        middle = ~(left | right)
        # Rows are candidate middle edges, columns their incident endpoints.
        from_left = (
            middle[:, :, None]
            & left[:, None, :]
            & (context[:, :, None] == context[:, None, :])
        )
        from_right = (
            middle[:, :, None]
            & right[:, None, :]
            & (source[:, :, None] == source[:, None, :])
        )
        # Require a bijection at each hop. This also rejects duplicate records
        # and prevents a single endpoint from supplying both paths.
        valid = (
            (middle.sum(1) == 2)
            & (from_left.sum(2) == middle).all(1)
            & (from_left.sum(1) == left).all(1)
            & (from_right.sum(2) == middle).all(1)
            & (from_right.sum(1) == right).all(1)
        )
        if not valid.all():
            raise ValueError("Expected two internally disjoint three-edge paths")

        value = sign
        if self.learned:
            positive = (sign + 1) * 0.5
            value = positive * self.positive + (1 - positive) * self.negative
        incoming = (from_left * value[:, None, :]).sum(2)
        outgoing = (from_right * value[:, None, :]).sum(2)
        paths = incoming * value * outgoing
        mean = paths.sum(1) * 0.5
        product = paths.masked_fill(~middle, 1).prod(1)
        return torch.stack((mean, product), dim=1)
