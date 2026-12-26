"""Independent numerical checks for R5171 using uncompressed Brier errors."""

import torch
from rtm_carry_online_budget_gate_fraction import conservative, curve, match


def check():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(5171)
    d = torch.tensor([[2.0, 0.0, -1.0, 2.0, 1.0, 1.0], [1.0, 1.0, 1.0, 4.0, 1.0, 0.0]])
    v = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.25, 0.0], [2.0, 1.0, 1.0, 1.0, 0.1, 0.0]])
    t = conservative(d, v)
    torch.testing.assert_close(
        t, torch.tensor([0.25, 0.0, 0.0, 0.0, 1.0, 0.0]), rtol=0, atol=0
    )
    assert not match(torch.zeros_like(v), t).any()
    # Independently form predictions, their truth errors and weighted second moments.
    n = 32768
    p = torch.rand(n)
    truth = torch.randint(2, (n,)).double()
    actions = torch.rand(n, 5)
    offset = actions - p[:, None]
    weights = torch.rand(n) / n
    index = torch.randint(216, (n,))
    b = torch.zeros(216, 5).index_add_(
        0, index, 2 * (weights * (truth - p))[:, None] * offset
    )
    c = torch.zeros(216, 5, 5).index_add_(
        0, index, weights[:, None, None] * offset[:, :, None] * offset[:, None, :]
    )
    z = torch.randn(216, 6).softmax(-1)[:, 1:]
    D, V, base = curve((b[None], c[None]), z)
    x = torch.rand(216)
    error = []
    for f in (x, match(V, x), torch.zeros_like(x), torch.ones_like(x)):
        policy = p + (offset * z[index]).sum(1)
        predicted = actions[:, 4] + f[index] * (policy - actions[:, 4])
        gain = weights @ ((p - truth).square() - (predicted - truth).square())
        error.append(abs(gain.item() - (base + ((D - V * f) * f).sum()).item()))
    assert max(error) < 1e-12
    print("max", max(error))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    check()
