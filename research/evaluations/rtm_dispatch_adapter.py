"""R5964/65. Train matched readers and write through the frozen last block."""

from time import perf_counter

import numpy as np
import rtm_context_bind as tail
import rtm_dispatch_memory as memory
import torch
from torch import nn

ARMS = ("joint", "episode", "relation", "off")
RANK = 8
SEED = 5961
STEPS = 32


def network():
    torch.manual_seed(SEED)
    return nn.Sequential(nn.Linear(3, RANK), nn.Tanh(), nn.Linear(RANK, 1))


def code(model, x):
    return model(x).squeeze(-1)


def pack(model):
    return {
        k.replace(".", "_"): v.detach().cpu().numpy()
        for k, v in model.state_dict().items()
    }


def fit(features, writer=None):
    model = network()
    opt = torch.optim.Adam(model.parameters(), lr=0.04)
    target = torch.tensor([1.0, -1.0]).repeat(20)
    roles = torch.tensor([1.0, -1.0])[:, None]
    trace = []
    for _ in range(STEPS):
        opt.zero_grad()
        value = roles * code(model, features[:40])
        if writer is not None:
            value = writer.margin(value, 40)
        loss = nn.functional.softplus(-roles * target * value).mean()
        if not loss.isfinite():
            raise ArithmeticError("Unstable fit")
        loss.backward()
        opt.step()
        trace.append(loss.item())
    return model.eval(), np.asarray(trace)


class Writer:
    def __init__(self, net, name, x, m):
        self.text = net.model.language_model
        self.name = name
        self.x, self.r, self.g = (
            torch.from_numpy(x[key]).float() for key in ("mlpInput", "residual", "gate")
        )
        self.cap = m["question"]["softcap"]
        self.head = net.lm_head.weight[m["question"]["tokenIds"]].detach().double().T
        self.order = torch.tensor([1.0, -1.0])
        train = self.x[:40].clone().requires_grad_(True)
        pred = self.forward(train, 40)[1]
        loss = (pred[..., 0] - pred[..., 1]).sum()
        self.grad = torch.autograd.grad(loss, train)[0].detach()
        unit = nn.functional.normalize(self.grad, dim=-1)
        self.direction = nn.functional.normalize(unit.mean((0, 1)), dim=0)
        self.sensitivity = torch.median(self.grad @ self.direction)
        if not torch.isfinite(self.sensitivity) or self.sensitivity <= 0:
            raise ArithmeticError("Training gradient undefined")
        self.raw = torch.from_numpy(x["logits"].astype(float))
        self.base = self.balance(self.raw).float()
        self.limit = 0.1 * torch.linalg.vector_norm(self.x, dim=-1)

    def forward(self, x, n):
        h = tail.resume(self.text, x, self.r[:n], self.g[:n], self.name)
        raw = h.double() @ self.head
        return h, self.cap * (raw / self.cap).tanh() if self.cap else raw

    def balance(self, logit):
        return ((logit[..., 0] - logit[..., 1]) * self.order).mean(-1)

    def shifted(self, value, n):
        step = (value - self.base[:n])[..., None] * self.order / self.sensitivity
        step = torch.clamp(step, -self.limit[:n], self.limit[:n])
        return self.x[:n] + step[..., None] * self.direction, step

    def margin(self, value, n):
        return self.balance(self.forward(self.shifted(value, n)[0], n)[1])


@torch.no_grad()
def replay(w, model, z):
    # Two possible orientations of the report. Correction recomputes the
    # positive branch from the same memory after a negative link, in order.
    roles = torch.tensor([1.0, -1.0])[:, None]
    masks = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    target = code(model, masks[:, None, :] * z) * roles[:, None, :]
    values, step = w.shifted(target, len(z))
    off = w.x[None, None].expand(2, 1, -1, -1, -1)
    values = torch.cat((values, off), dim=1)
    states = []
    logits = []
    for sign in (0, 1, 0):
        if sign == 0 and states:
            plus = code(model, masks[:, None, :] * z)
            fresh = w.shifted(plus, len(z))[0]
            inp = torch.cat([fresh, w.x[None]], dim=0)
        else:
            inp = values[sign]
        h, y = w.forward(inp, len(z))
        states.append(h)
        logits.append(y)
    if not torch.equal(states[0], states[2]) or not torch.equal(logits[0], logits[2]):
        raise ArithmeticError("Restoration mismatch")
    h = torch.stack(states)
    y = torch.stack(logits)
    gap = float((y[:, -1] - w.raw).abs().max())
    if gap > 1e-3 or not y.isfinite().all():
        raise ArithmeticError("No-write discrepancy")
    return values, y, h, step, gap


def evaluate(net, tok, name, x, m):
    begin = perf_counter()
    bank = memory.features(x)
    z = torch.from_numpy(bank["features"]).float()
    w = Writer(net, name, x, m)
    prepared = perf_counter()
    direct, baseline = fit(z)
    start = perf_counter()
    model, loss = fit(z, w)
    trained = perf_counter()
    inputs, logits, h, step, gap = replay(w, model, z)
    replayed = perf_counter()
    # Replay with the ordinary LM forward on a subset of previously unseen prompts.
    with torch.no_grad():
        indexes = np.arange(80, 104)
        strings = x["prompts"][indexes].ravel()
        subset = inputs[0, [3, 0]][:, indexes].flatten(1, 2).numpy()
        ref = logits[0, [3, 0]][:, indexes].flatten(1, 2).numpy()
        checked, errors = tail.live(
            net, tok, strings, subset, ref, m["question"]["tokenIds"]
        )
        codes = code(model, z).numpy()
        external = code(direct, z).numpy()
    return {
        "prepared": prepared - begin,
        "externalSeconds": start - prepared,
        "internalSeconds": trained - start,
        "readSeconds": replayed - trained,
        "trainRows": STEPS * 160,
        "gradientRows": 80,
        "extraRows": 3 * 4 * 208,
        "cap": 0.1,
        "seed": SEED,
        "steps": STEPS,
        "liveIndices": [int(j + 160) for j in checked],
        "liveErrors": errors,
        "offError": gap,
        "restored": 0,
        "arms": ARMS,
    }, {
        **bank,
        **{"joint_" + k: v for k, v in pack(model).items()},
        **{"external_" + k: v for k, v in pack(direct).items()},
        "gradient": w.grad.numpy(),
        "direction": w.direction.numpy(),
        "sensitivity": w.sensitivity.numpy(),
        "training": loss,
        "baseline": baseline,
        "code": codes,
        "direct": external,
        "step": step.numpy(),
        "logits": logits.numpy(),
        "state": h[:, 0].numpy(),
    }
