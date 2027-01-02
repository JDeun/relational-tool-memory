"""Learn how much recurrent history to retain from the four-day prediction loss."""

import rtm_repair_memodayblind_layer as flow
import torch
from torch import nn
from torch.nn import functional as F

STEPS = 384
BATCH = 256


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(37, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.constant_(self.hidden[-1].bias, -2.0)

    def forward(self, x, state, signal):
        """Predict the attenuation fraction for each order independently."""
        features = torch.cat(
            [
                x[..., :, :3].flatten(-2),
                x[..., 0, 3:],
                state,
                signal[..., None].to(dtype=x.dtype),
            ],
            dim=-1,
        )
        return torch.sigmoid(self.hidden(features).squeeze(-1))


def fit(net, tail, rec, x, state, signal, ids, y, seed):
    """Fit only the gate with fixed order slots, causal states and reader weights."""
    if any(p.requires_grad for p in net.parameters()):
        raise ValueError("The delivery reader must be frozen")
    x = x.detach().reshape(-1, 4, 11)
    state = state.detach().reshape(-1, 16)
    signal = signal.detach().reshape(-1)
    ids, y = ids.reshape(-1), y.reshape(-1)
    if not len(x) or any(len(v) != len(x) for v in (state, signal, ids, y)):
        raise ValueError("Expected aligned training orders")
    rec = {k: v.detach() for k, v in rec.items()}
    torch.manual_seed(seed)
    gate = Gate().to(device=x.device, dtype=x.dtype)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    batches = torch.randint(len(x), (STEPS, BATCH), generator=gen, device=x.device)
    opt = torch.optim.AdamW(
        gate.parameters(), lr=0.01, weight_decay=0.01, foreach=False
    )
    losses = []
    with torch.enable_grad():
        for step, idx in enumerate(batches):
            if step == 288:
                opt.param_groups[0]["lr"] *= 0.2
            opt.zero_grad(set_to_none=True)
            current, prior = x[idx], state[idx]
            g = gate(current, prior, signal[idx])
            retained = prior * (1 - g[:, None])
            raw = torch.cat([current, retained[:, None, :].expand(-1, 4, -1)], -1)
            code = net.encode(raw).reshape(-1, 16)
            sub = flow.pick(rec, ids[idx])
            logits, _ = flow.read(net, tail, sub, code, net.path)
            loss = F.cross_entropy(logits, y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
    opt.zero_grad(set_to_none=True)
    return gate.eval().requires_grad_(False), torch.stack(losses)
