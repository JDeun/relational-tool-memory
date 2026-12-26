"""Choose a late memory update once for each pair of displayed option orders."""

import torch


def route(d, agree, confidence, beta):
    """Return paired decisions and the signed write for each individual display."""
    if (
        not all(
            isinstance(t, torch.Tensor)
            and t.is_floating_point()
            and t.device == d.device
            for t in (d, agree, confidence, beta)
        )
        or d.ndim != 1
        or not d.numel()
        or d.numel() % 2
        or agree.shape != d.shape
        or confidence.shape != (d.numel() // 2,)
        or beta.shape != (12, 2)
    ):
        raise ValueError(
            "Expected paired floating signals and coefficients on one device"
        )

    signed = d.double()
    cases = agree.double()
    relation = signed[::2]
    a = (cases[::2] - cases[1::2]) / 2
    ed = a * (1 - relation.abs())
    x = torch.stack(
        (
            torch.ones_like(relation),
            relation.abs(),
            a.abs(),
            ed.abs(),
            (relation + ed).abs(),
            relation * a,
        ),
        dim=1,
    )
    features = torch.cat((x, x * (2 * confidence.double() - 1)[:, None]), dim=1)
    gain = features @ beta.double()
    valid = (
        (relation == -signed[1::2]).all()
        & (signed.abs() <= 1).all()
        & (cases.abs() <= 1).all()
        & ((confidence >= 0) & (confidence <= 1)).all()
        & torch.isfinite(beta).all()
        & torch.isfinite(gain).all()
    )
    if not valid:
        raise ValueError(
            "Inconsistent display signs, unbounded inputs or nonfinite gains"
        )

    # The off action has zero gain. Prefer the fused write on a near tie.
    threshold = gain.amax(dim=1).clamp_min(0) - 1e-12
    mode = torch.where(
        gain[:, 1] >= threshold, 2, (gain[:, 0] >= threshold).to(torch.int8)
    )
    choice = mode.repeat_interleave(2)
    fused = signed + cases * (1 - signed.abs())
    late = torch.where(choice == 0, 0.0, torch.where(choice == 1, signed, fused))
    return mode, late.to(dtype=d.dtype)
