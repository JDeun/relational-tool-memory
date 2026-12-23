"""Train trust readers with controlled access to the preceding orders."""

from operator import index

import rtm_repair_memodayflow_layer as flow
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("full", "probeOnly", "outcomeOnly", "neither", "external", "direct")
PATHS = ("internal",) * 4 + ("external", "direct")
SEEDS = (845205, 845206, 845207)
STEPS, BATCH = flow.STEPS, flow.BATCH
read, slots, pick = flow.read, flow.slots, flow.pick


class Reader(flow.Flow):
    """A fixed mask applies to recurrent inputs during both fitting and inference."""

    def __init__(self, width, arm):
        i = ARMS.index(arm) if isinstance(arm, str) else index(arm)
        if not 0 <= i < len(ARMS):
            raise ValueError("Unknown reader arm")
        super().__init__(width)
        self.arm = ARMS[i]
        self.path = PATHS[i]

    def history(self, x, previous, mode="joint"):
        if mode == "reset":
            return super().history(x, previous, mode)
        # Flow.encode_order still sees every slot of the current order.
        if self.arm in ("outcomeOnly", "neither"):
            x = x.clone()
            x[..., 2:] = 0
        if self.arm in ("probeOnly", "neither"):
            mode = "noFeedback"
        return super().history(x, previous, mode)


def fit(arm, tail, rec, training, seed):
    """Match R8446 optimizer, initialization and sampled streams within a seed."""
    x, previous, ids, y = training
    torch.manual_seed(seed)
    net = Reader(tail.width, arm).to(x.device)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    batches = torch.randint(len(x), (STEPS, BATCH), generator=gen, device=x.device)
    opt = torch.optim.AdamW(
        [
            {
                "params": list(net.gru.parameters()) + list(net.encode.parameters()),
                "lr": 0.012,
            },
            {
                "params": list(net.condition.parameters())
                + list(net.write.parameters()),
                "lr": 0.003,
            },
        ],
        weight_decay=0.01,
        foreach=False,
    )
    losses = []
    with torch.enable_grad():
        for step, idx in enumerate(batches):
            if step in (352, 464):
                for group in opt.param_groups:
                    group["lr"] *= 0.35
            opt.zero_grad(set_to_none=True)
            code, _ = net.encode_order(x[idx], previous[idx])
            sub = pick(rec, ids[idx].reshape(-1))
            logits, _ = read(net, tail, sub, code, net.path)
            loss = F.cross_entropy(logits, y[idx].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
    return net.eval().requires_grad_(False), torch.stack(losses)
