"""R8050. Add pairwise products to the joint encoder before its first tanh."""

import rtm_repair_memoquotaact_layer as base
import torch
from torch import nn
from torch.nn import functional as F

intervention = base.intervention


class JointEncoder(nn.Module):
    def __init__(self, linear):
        super().__init__()
        # Reuse the initialized parameters and their original checkpoint names.
        self.weight = linear.weight
        self.bias = linear.bias
        self.cross = nn.Linear(10, linear.out_features, bias=False)
        nn.init.zeros_(self.cross.weight)
        self.register_buffer(
            "pairs", torch.triu_indices(5, 5, offset=1), persistent=False
        )

    def forward(self, x):
        left, right = self.pairs
        products = x[:, left] * x[:, right]
        return F.linear(x, self.weight, self.bias) + self.cross(products)


class Memory(base.Memory):
    """Leave all three local encoders, masks and write operations unchanged."""

    def __init__(self, width, rank=8):
        super().__init__(width, rank)
        self.encode[3] = JointEncoder(self.encode[3])
