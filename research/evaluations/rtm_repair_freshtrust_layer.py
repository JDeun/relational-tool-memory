"""A frozen trust readout on the four support channels of KernelMemory."""

import torch
from rtm_repair_reliant_layer import KernelMemory, projection, vote


class LearnedMemory(KernelMemory):
    def __init__(self, gram, axis, beta):
        super().__init__(gram, axis)
        beta = torch.as_tensor(beta, dtype=torch.float64).detach().clone()
        if beta.shape != (20,) or not torch.isfinite(beta).all():
            raise ValueError("Expected twenty finite readout coefficients")
        if not torch.isfinite(self.gram).all() or not torch.isfinite(self.axis).all():
            raise ValueError("Nonfinite support matrix or answer axis")
        self.register_buffer("beta", beta)
        self.register_buffer("agreement", torch.zeros_like(self.weight))
        self.register_buffer("margin", torch.zeros_like(self.weight))
        self.register_buffer("cosine", torch.zeros_like(self.weight))

    @torch.no_grad()
    def replace(self, receipt):
        super().replace(receipt)
        self.agreement.zero_()
        self.margin.zero_()
        for i in range(2):
            held = self.variant == i
            prediction = projection(self.gram, self.gram, self.receipt * ~held)
            target = self.receipt[:, None] * held
            self.agreement.add_((vote(prediction) * target).mean(-1))
            self.margin.add_((prediction * target).mean(-1))

        # Form the 2 x 2 Gram matrix of the two within-input differences.
        # Rows 0 and 1 precede the opposite responses in rows 2 and 3.
        left = self.gram[..., :2, :] - self.gram[..., 2:, :]
        differences = left[..., :2] - left[..., 2:]
        norms = differences.diagonal(dim1=-2, dim2=-1)
        denom = norms.clamp_min(4e-12).prod(-1).sqrt()
        orientation = (self.receipt[:, 0] * self.receipt[:, 1])[:, None]
        similarity = orientation * differences[..., 0, 1] / denom
        self.cosine.copy_(similarity.clamp(-1, 1))
        self.cosine.masked_fill_((norms <= 4e-12).any(-1), 0)
        withheld = (self.receipt == 0).any(-1, keepdim=True)
        for statistic in (self.agreement, self.margin, self.cosine):
            statistic.masked_fill_(withheld, 0)

    def read(self, cross, route, unweighted=False):
        x, basic = super().read(cross, route, unweighted=True)
        if unweighted:
            return x, basic
        slot = 2 * route[:, 0] + route[:, 1]
        features = torch.cat(
            [
                x,
                vote(x),
                x * self.agreement[slot],
                x * self.margin[slot],
                x * self.cosine[slot],
            ],
            dim=1,
        )
        return x, torch.tanh((features @ self.beta) / 2)
