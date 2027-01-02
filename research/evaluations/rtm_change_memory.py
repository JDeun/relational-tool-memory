"""Three shared recurrent cells. Only one action and one bit arrive per round."""

import base64
import hashlib

import numpy as np
import torch
from rtm_change_world import train_set
from torch import nn
from torch.nn import functional as F

WIDTH = 12
TRAIN = (224, 96, 80)
NEURAL = ("joint", "mute", "solo", "reverse", "last", "greedy", "external")


def start(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


class Cells(nn.Module):
    def __init__(self):
        super().__init__()
        self.write = nn.Linear(2 * WIDTH + 2, 2 * WIDTH)
        self.read = nn.Linear(WIDTH, 1)
        with torch.no_grad():
            self.write.bias[WIDTH:].fill_(-2.0)

    def logits(self, h):
        return self.read(h).squeeze(-1)

    def forward(self, h, one, y, mode="joint"):
        # Each target gets its own state, plus the selected tool's previous
        # state and its observed bit. Muting retains a local recurrent cell.
        chosen = one.unsqueeze(2)
        signed = 2 * y[:, None, None] - 1
        if mode == "mute":
            source = h
            feedback = signed * chosen
        else:
            source = (h * chosen).sum(1, keepdim=True).expand_as(h)
            feedback = signed * (
                2 * chosen - 1 if mode == "reverse" else torch.ones_like(chosen)
            )
        data = torch.cat([h, source, chosen, feedback], 2)
        value, gate = self.write(data).chunk(2, dim=2)
        return h + gate.sigmoid() * (value.tanh() - h)


def export(model):
    return {
        name: base64.b64encode(
            p.detach().cpu().numpy().astype("<f4").tobytes()
        ).decode()
        for name, p in model.named_parameters()
    }


def fit(seed, shape=TRAIN):
    start(seed)
    models = [Cells(), Cells()]
    models[1].load_state_dict(models[0].state_dict())
    optim = [
        torch.optim.AdamW(m.parameters(), lr=0.012, weight_decay=1e-4, foreach=False)
        for m in models
    ]
    digest = hashlib.sha256()
    trace = []
    for batch in train_set(seed, *shape):
        digest.update(batch.astype("u1").tobytes())
        a = torch.from_numpy(batch[:, :, 0])
        one = F.one_hot(a, 3).float()
        y = torch.from_numpy(batch[:, :, 1]).float()
        loss_pair = []
        for m, opt, mode in zip(models, optim, ("joint", "mute"), strict=True):
            h = torch.zeros((a.size(1), 3, WIDTH))
            pred = []
            for k in range(len(a)):
                pred.append((m.logits(h) * one[k]).sum(1))
                h = m(h, one[k], y[k], mode)
            loss = F.binary_cross_entropy_with_logits(torch.stack(pred), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            loss_pair.append(float(loss.detach()))
        trace.append(loss_pair)
    return [m.eval() for m in models], {
        "trace": trace,
        "digest": digest.hexdigest(),
        "weights": [export(m) for m in models],
    }


def outside(params, h, chosen, y):
    # Explicit external recurrence from a parameter table, no Cells forward call.
    sel = chosen.unsqueeze(-1)
    event = (2 * y[:, None, None] - 1).expand_as(sel)
    key = torch.sum(h * sel, dim=1, keepdim=True).expand_as(h)
    z = F.linear(
        torch.cat((h, key, sel, event), dim=-1),
        params["write.weight"],
        params["write.bias"],
    )
    return h + torch.sigmoid(z[:, :, WIDTH:]) * (torch.tanh(z[:, :, :WIDTH]) - h)


class Agent:
    def __init__(self, models, size, mode):
        if mode not in NEURAL:
            raise ValueError(mode)
        self.mode = mode
        self.net = models[int(mode == "solo")]
        self.params = dict(self.net.named_parameters())
        self.h = torch.zeros(size, 3, WIDTH)
        self.out = self.h
        self.n = np.zeros((size, 3))
        self.age = np.zeros_like(self.n)
        self.ledger = []

    def mean(self):
        if self.mode == "external":
            v = F.linear(
                self.out, self.params["read.weight"], self.params["read.bias"]
            ).squeeze(-1)
        else:
            v = self.net.logits(self.out)
        return v.sigmoid().detach().numpy().astype(np.float64)

    def choose(self):
        v = self.mean()
        if self.mode != "greedy":
            v += 0.27 / np.sqrt(1 + self.n) + 0.12 * np.minimum(self.age / 18, 1)
        return v.argmax(1)

    @torch.no_grad()
    def record(self, actions, outcomes, final_mute=False):
        self.ledger.append((actions.copy(), outcomes.copy()))
        one = F.one_hot(torch.from_numpy(actions).long(), 3).float()
        y = torch.from_numpy(outcomes).float()
        hot = one.numpy()
        self.age = (self.age + 1) * (1 - hot)
        self.n = 0.975 * self.n + hot
        if self.mode == "external":
            self.h = self.out = outside(self.params, self.h, one, y)
        elif self.mode == "last":
            self.out = self.net(self.h, one, y)
            self.h = self.net(self.h, one, y, "mute")
        else:
            mode = "mute" if final_mute or self.mode in ("mute", "solo") else self.mode
            self.h = self.out = self.net(self.h, one, y, mode)

    def fingerprint(self):
        d = hashlib.sha256()
        for x in (
            self.h.numpy(),
            self.out.numpy(),
            self.n,
            self.age,
            self.mean(),
            self.choose(),
        ):
            d.update(x.tobytes())
        return d.hexdigest()

    def correct(self, time, rows, values):
        actions, bits = self.ledger[time]
        fixed = bits.copy()
        fixed[rows] = values
        evidence = self.ledger.copy()
        evidence[time] = (actions, fixed)
        new = Agent([self.net, self.net], len(bits), self.mode)
        for a, y in evidence:
            new.record(a, y)
        return new
