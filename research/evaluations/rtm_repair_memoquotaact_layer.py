"""Learn three receipt writes and a joint write before action generation."""

import math
from contextlib import contextmanager

import torch
from torch import nn


class Memory(nn.Module):
    """Read past, current, probe, reliability and preference in that order."""

    def __init__(self, width, rank=8):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (width, rank)):
            raise ValueError("Expected positive integer width and rank")
        self.encode = nn.ModuleList(nn.Linear(5, rank) for _ in range(4))
        self.write = nn.ModuleList(nn.Linear(rank, width, bias=False) for _ in range(4))
        for layer in self.write:
            nn.init.normal_(layer.weight, std=0.08)
        visible = torch.ones(4, 5)
        visible[:3, :3] = torch.eye(3)
        self.register_buffer("visible", visible, persistent=False)

    def forward(self, receipts, drop=None):
        if drop not in (None, "joint", "individual"):
            raise ValueError("Unknown memory ablation")
        if (
            not isinstance(receipts, torch.Tensor)
            or receipts.dtype != torch.float32
            or receipts.device != self.visible.device
            or receipts.ndim != 2
            or receipts.shape[1] != 5
            or not receipts.shape[0]
            or not ((receipts == 0) | (receipts.abs() == 1)).all()
        ):
            raise ValueError("Expected a nonempty float32 matrix of five ternary codes")
        local = receipts[:, :3] != 0
        active = torch.cat((local, local.any(1, keepdim=True)), dim=1)
        if drop == "joint":
            active[:, 3] = False
        elif drop == "individual":
            active[:, :3] = False
        # Recompute the joint code from the available receipts on every call.
        outputs = []
        for i, (encode, write) in enumerate(zip(self.encode, self.write, strict=True)):
            code = torch.tanh(encode(receipts * self.visible[i]))
            outputs.append(torch.tanh(write(code)))
        return torch.stack(outputs, dim=1).float().masked_fill(~active[..., None], 0)


@contextmanager
def intervention(memory, receipts, block, positions, drop=None, scale=0.3):
    """Add RMS-scaled writes for one forward pass without editing the source."""
    if not math.isfinite(scale):
        raise ValueError("Expected a finite intervention scale")
    values = memory(receipts, drop=drop)
    batch, slots, width = values.shape
    if (
        not isinstance(positions, torch.Tensor)
        or positions.dtype != torch.long
        or positions.device != values.device
        or positions.shape != (batch, 4)
        or slots != 4
        or (positions < 0).any()
        or (positions.diff(dim=1) != 1).any()
    ):
        raise ValueError("Expected four consecutive positions per batch row")
    rows = torch.arange(batch, device=positions.device)[:, None]
    calls = 0

    def hook(module, args, kwargs):
        nonlocal calls
        calls += 1
        if calls != 1:
            raise ValueError("Repeated decoder block")
        h = args[0] if args else kwargs.get("hidden_states")
        if (
            not isinstance(h, torch.Tensor)
            or not h.is_floating_point()
            or h.ndim != 3
            or h.device != positions.device
            or h.shape[0] != batch
            or h.shape[2] != width
            or (positions[:, -1] >= h.shape[1] - 1).any()
        ):
            raise ValueError(
                "Expected aligned hidden states and slots before the last token"
            )
        selected = h[rows, positions]
        if selected.dtype in (torch.float16, torch.bfloat16):
            selected = selected.float()
        rms = torch.linalg.vector_norm(selected, dim=-1, keepdim=True) / math.sqrt(
            width
        )
        edited = h.clone()
        edited[rows, positions] = (selected + scale * rms * values).to(h.dtype)
        if args:
            return (edited, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": edited}

    with block.register_forward_pre_hook(hook, with_kwargs=True):
        yield
    if calls != 1:
        raise ValueError("Expected exactly one decoder block call")
