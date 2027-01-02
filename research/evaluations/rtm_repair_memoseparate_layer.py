"""R7945. Keep past, recent and joint evidence separate until the bounded write."""

from numbers import Integral

import torch
from rtm_repair_memolearn_layer import rms
from torch import nn

LIMIT = 0.025
PATHS = ("internal", "external", "constant", "early", "unpaired")


class Reader(nn.Module):
    """The unpaired control differs from the internal reader only in its loss."""

    def __init__(self, width, mode):
        super().__init__()
        if isinstance(width, bool) or not isinstance(width, Integral) or width <= 0:
            raise ValueError("Expected a positive integer width")
        if mode not in PATHS:
            raise ValueError("Unknown readout")
        self.mode = mode
        self.width = int(width)
        self.encoders = nn.ModuleList(nn.Linear(57, 4, bias=False) for _ in range(3))
        self.condition = nn.Linear(self.width, 12, bias=False)
        self.write = nn.Linear(12, self.width, bias=False)
        nn.init.normal_(self.write.weight, std=0.02)

    def encode(self, key, trust):
        """Return four coordinates for each slot, using both audited error rates."""
        if (
            not isinstance(key, torch.Tensor)
            or key.ndim != 3
            or key.shape[1:] != (3, 19)
            or not len(key)
            or not key.is_floating_point()
            or not torch.isfinite(key).all()
        ):
            raise ValueError("Expected three finite 19-feature observations per row")
        if (
            not isinstance(trust, torch.Tensor)
            or trust.shape != (len(key), 2)
            or not trust.is_floating_point()
            or not ((trust >= 0) & (trust <= 1)).all()
        ):
            raise ValueError("Expected two error rates in [0, 1] per row")
        x = key.to(self.write.weight)
        if self.mode == "early":
            x = x.mean(1, keepdim=True).expand_as(x)
        e, f = (1 - 2 * trust.to(x)).unbind(1)
        design = torch.cat((x, x * e[:, None, None], x * f[:, None, None]), dim=-1)
        return torch.stack(
            [layer(design[:, i]) for i, layer in enumerate(self.encoders)], dim=1
        ).tanh()

    def forward(self, tail, rec, key, trust, drop=None):
        """Return logits, displacement and per-slot L2 norms after modulation."""
        if drop is not None and (
            isinstance(drop, bool)
            or not isinstance(drop, Integral)
            or drop not in range(3)
        ):
            raise ValueError("Drop must select slot 0, 1 or 2")
        code = self.encode(key, trust)
        h = rec["h"]
        if (
            not isinstance(h, torch.Tensor)
            or h.shape != (len(key), self.width)
            or not h.is_floating_point()
            or not torch.isfinite(h).all()
        ):
            raise ValueError("Expected a finite pre-MLP state per row")
        state = torch.ones_like(h) if self.mode == "constant" else h / rms(h)
        modulation = 1 + 0.25 * self.condition(state.to(code)).tanh()
        slots = code * modulation.reshape_as(code)
        if drop is not None:
            # Preserve the other encodings and the original observation history.
            slots = slots.clone()
            slots[:, drop] = 0
        displacement = self.write(slots.flatten(1))
        relative = LIMIT * torch.tanh(displacement / LIMIT)
        if self.mode == "external":
            final = tail.replay(h, rec["skip"], rec["aux"])
            delta = rms(final) * relative
            final = final + delta
        else:
            delta = rms(h) * relative
            final = tail.replay(h + delta, rec["skip"], rec["aux"])
        return tail.project(final), delta, slots.norm(dim=-1)
