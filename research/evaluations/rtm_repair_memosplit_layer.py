"""Learn which experience to use from unscreened candidate scores."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


class Split(nn.Module):
    """The action at the current state never enters the selector."""

    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, 8, bias=False)
        self.trust = nn.Parameter(torch.zeros(()))
        self.sharp = nn.Parameter(torch.ones(()))
        self.read = nn.Linear(6, 24)
        self.write = nn.Linear(24, width, bias=False)
        nn.init.normal_(self.write.weight, std=0.08)
        self.register_buffer("sign", torch.tensor([-1.0, 1.0]), persistent=False)

    def attention(self, h, x, arm):
        peak = x[:, 5:13].reshape(-1, 4, 2)
        if arm in ("noHistory", "noHistoryFit"):
            peak = torch.zeros_like(peak)
        match = x[:, 13:17, None] * x[:, 17:, None] * self.sign
        if arm == "noCheck":
            match = torch.zeros_like(match)
        text = self.query(F.normalize(h.float(), dim=-1)).reshape(-1, 4, 2)
        if arm == "noQuery":
            text = torch.zeros_like(text)
        score = (32 * self.sharp) * peak + (6 * self.trust) * match + text
        return score.flatten(1).softmax(-1).reshape(-1, 4, 2)

    def forward(self, h, x, arm):
        if x.ndim != 2 or x.shape != (len(h), 18) or h.ndim != 2:
            raise ValueError(
                "Expected query, receipts, signed support, diagnostic and report"
            )
        a = self.attention(h, x, arm)
        receipts = x[:, :4]
        if arm == "noReceipts":
            receipts = torch.zeros_like(receipts)
        u, v, s, t = receipts.unbind(1)
        main, partner = -u * v, -s * t
        state = torch.stack([x[:, 4], main, partner, main * partner], dim=1)
        # No multiplication between the signed candidate and the present state.
        raw = torch.cat(
            [
                state[..., None, None].expand(-1, -1, 2, 1),
                self.sign[None, None, :, None].expand(len(x), 4, -1, 1),
                receipts[:, None, None, :].expand(-1, 4, 2, -1),
            ],
            -1,
        )
        value = self.write(self.read(raw).tanh()).tanh()
        return (a[..., None] * value).sum(dim=2)


@contextmanager
def place(module, memory, x, arm):
    calls = 0

    def hook(_, args, kwargs):
        nonlocal calls
        calls += 1
        h = args[0] if args else kwargs["hidden_states"]
        external = arm == "external"
        if calls != 1 or h.ndim != 3 or h.shape[1] < (1 if external else 5):
            raise ValueError("Invalid intervention point")
        slots = memory(h[:, -1], x, arm)
        pos = slice(-1, None) if external else slice(-5, -1)
        original = h[:, pos].float()
        change = slots.sum(1, keepdim=True) if external else slots
        rms = original.square().mean(-1, keepdim=True).sqrt()
        updated = h.clone()
        updated[:, pos] = (original + 0.3 * rms * change).to(h.dtype)
        if args:
            return (updated, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": updated}

    with module.register_forward_pre_hook(hook, with_kwargs=True):
        yield
    if calls != 1:
        raise ValueError("Intervention missing")
