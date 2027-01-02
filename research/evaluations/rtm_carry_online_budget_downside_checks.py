"""Verify the asymmetric training loss, restore ordinary evaluation and check all rows."""

import rtm_carry_online_budget_downside as study
import torch

PATH = study.data.root / "rtm-autoresearch-3392-downside-score.json"


def contracts():
    # Opposite prediction changes have different realized costs.
    # Apply the penalty before summing over the two requests.
    p = torch.tensor([[[0.5, 0.5]]], dtype=torch.float64)
    y = torch.ones_like(p)
    delta = torch.tensor([[[0.1, -0.1]]], dtype=torch.float64)
    weights = torch.ones_like(p[..., 0])
    alpha = torch.ones_like(weights, requires_grad=True)
    cost = study.loss(alpha, p, delta, y, weights, 1.0)
    plain = study.loss(alpha, p, delta, y, weights, 0.0)
    torch.testing.assert_close(
        cost, torch.tensor(0.13, dtype=torch.float64), rtol=0, atol=1e-15
    )
    torch.testing.assert_close(
        plain, torch.tensor(0.02, dtype=torch.float64), rtol=0, atol=1e-15
    )
    # Derivative of 2*(.5+.1a)^2+(.5-.1a)^2 at a=1 is .16.
    torch.testing.assert_close(
        torch.autograd.grad(cost, alpha)[0],
        torch.full_like(weights, 0.16),
        atol=1e-15,
        rtol=0,
    )
    assert study.loss(alpha, p, delta, y, weights * 0, 1.0).item() == 0.0
    print("request loss, derivative and zero-weight checks passed")


if __name__ == "__main__":
    contracts()
    study.base.checks.audit(
        PATH,
        study.output,
        study.study.paths(study.data.root),
        study.REF,
        fewer_losses=True,
    )
