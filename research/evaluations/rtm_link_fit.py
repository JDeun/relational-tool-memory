"""R1166–68. Learn a bit for preserving assignments between past and later evidence."""

import math

import torch

DIGEST = "4ed27b411d5b54ce8d6f331d0be400d928df74d2a0a64a5feecc5a25243c196a"
BATCH = 32
STEPS = 32


class Assignment:
    def __init__(self, categories, twin, device):
        c = torch.as_tensor(categories, device=device, dtype=torch.long)
        t = torch.as_tensor(twin, device=device, dtype=torch.long)
        n = len(c)
        ids = torch.arange(n, device=device)
        assert torch.equal(t[t], ids) and (t != ids).all()
        a, b = torch.triu_indices(n, n, 1, device=device)
        keep = t[a] != b
        self.i, self.j = a[keep], b[keep]
        self.t, self.c = t, c
        assert len(self.i) == n * (n - 2) // 2 and n >= 6
        self.one_hot = torch.nn.functional.one_hot(c, 12)

    def loss(self, p):
        # Unordered assignments. Exclude both whole twin pairs from counts.
        i, j, t, c = self.i, self.j, self.t, self.c
        one = self.one_hot.to(p.dtype)

        def columns(q):
            totals = q @ one

            def value(a, b):
                z = c[a]
                same = q[..., a] + q[..., t[a]] * (c[t[a]] == z)
                other = q[..., b] * (c[b] == z) + q[..., t[b]] * (c[t[b]] == z)
                return 1 + 0.5 * (totals[..., z] - same - other)

            return value(i, j).log() - value(j, i).log()

        contrast = columns(p) - columns(1 - p)
        x, y = p[..., i], p[..., j]
        same = x * y + (1 - x) * (1 - y)
        return (
            math.log(2) * same
            + x * (1 - y) * torch.nn.functional.softplus(-contrast)
            + (1 - x) * y * torch.nn.functional.softplus(contrast)
        ).mean(-1)


def fit(train, signal, device):
    log = torch.tensor(train["log"], dtype=torch.float64, device=device)
    cost = Assignment(train["category"], train["twin"], device)
    w = torch.zeros(8, 8, device=device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    # Recompute the four batches for backpropagation instead of retaining all LM activations.
    for step in range(STEPS):
        temp = 0.25 ** (step / (STEPS - 1))
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            raw = torch.cat([signal(w, i) for i in range(4)])
        raw.requires_grad_(True)
        assert raw.shape == log.shape == (128,)
        loss = cost.loss(((log + 16 * raw.double()) / temp).sigmoid())
        gradient = torch.autograd.grad(loss, raw)[0]
        for i, (s, g) in enumerate(
            zip(raw.detach().split(BATCH), gradient.split(BATCH), strict=True)
        ):
            output = signal(w, i)
            torch.testing.assert_close(output.detach(), s, atol=1e-6, rtol=0)
            output.backward(g)
        assert torch.isfinite(w.grad).all() and loss.isfinite()
        losses.append(float(loss.detach()))
        opt.step()
    return w.detach(), losses
