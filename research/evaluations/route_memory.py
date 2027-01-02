"""Sparse invocation of shared graph updates. One node per latent delivery state."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

N = 64
WIDTH = 12
NEAR = torch.arange(N)[:, None] ^ (1 << torch.arange(6))
MODES = ("inside", "off", "reverse", "late")


def tensors(data):
    return tuple(torch.as_tensor(x, dtype=torch.float64) for x in data)


def select(scores):
    if len(scores) % N:
        raise ValueError("Partial batch")
    index = torch.argsort(scores.reshape(-1, N), dim=1, descending=True, stable=True)[
        :, : N // 2
    ]
    return (index + torch.arange(0, len(scores), N)[:, None]).flatten()


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Linear(4, WIDTH)
        self.self_map = nn.Linear(WIDTH, WIDTH, bias=False)
        self.read = nn.Linear(WIDTH + 2, WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, 1, bias=False)

    def forward(self, h, info, mode):
        f, attention, hints, baseline = info
        u = self.local(f) + self.self_map(h)
        if mode == "off":
            h = u.tanh()
        else:
            msg = (attention[..., None] * h[:, NEAR]).sum(2)
            g = self.read(torch.cat((msg, hints), dim=-1))
            if mode == "inside":
                h = (u + g).tanh()
            elif mode == "reverse":
                h = (u - g).tanh()
            elif mode == "late":
                h = u.tanh() + g
            else:
                raise ValueError(mode)
        return h, baseline + self.out(h).squeeze(-1)


class Routes(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = Block()
        self.sharp = nn.Parameter(torch.zeros(()))
        self.scale = nn.Parameter(torch.zeros(()))
        self.gate1 = nn.Linear(21, 24)
        self.gate2 = nn.Linear(24, 1)
        self.double()

    def write(self, old, current):
        e = (1 - old).sum(1)
        r = (1 - current).sum(1)
        low = e.amin(1, keepdim=True)
        z = e - low
        neighbors = z[:, NEAR]
        a = torch.softmax(-self.sharp.exp() * neighbors, dim=-1)
        gap = (z - (a * neighbors).sum(-1)) / 4
        f = torch.stack((z / 4, r / 4, low.expand_as(z) / 4, (z + r) / 8), dim=-1)
        return (
            f,
            a,
            torch.stack((gap, a.square().sum(-1) - 1 / 6), dim=-1),
            -self.scale.exp() * (z + r),
        )

    def features(self, h, p, tasks, probes, fees):
        return torch.cat(
            (
                (p[..., None] * h).sum(1),
                1 - p.square().sum(1, keepdim=True),
                (p[:, None] * tasks).sum(-1),
                (p[:, None] * probes).sum(-1),
                fees,
            ),
            dim=1,
        )

    def rank(self, features):
        return self.gate2(self.gate1(features).tanh()).squeeze(-1)

    def dense(self, x, mode):
        state = self.write(*x[:2])
        h = x[0].new_zeros(len(x[0]), N, WIDTH)
        for _ in range(3):
            h, score = self.block(h, state, mode)
            yield h, score

    @torch.inference_mode()
    def run(self, data, mode="inside", rule="adaptive", random_rank=None):
        x = tensors(data)
        info = self.write(*x[:2])
        count = len(x[0])
        h = x[0].new_zeros(count, N, WIDTH)
        h, score = self.block(h, info, mode)
        p = score.softmax(-1)
        depth = torch.ones(count, dtype=torch.int64)
        rank = torch.zeros(count, dtype=torch.float64)
        if rule in ("adaptive", "entropy", "random"):
            if rule == "adaptive":
                rank = self.rank(self.features(h, p, *x[2:]))
            elif rule == "entropy":
                rank = -(p * p.log()).sum(-1)
            else:
                rank = torch.as_tensor(random_rank, dtype=torch.float64)
                if rank.shape != (count,):
                    raise ValueError("Need a random permutation per batch")
            idx = select(rank)
            small = tuple(t.index_select(0, idx) for t in info)
            h = h.index_select(0, idx)
            for _ in range(2):
                h, new_score = self.block(h, small, mode)
                depth[idx] += 1
            p.index_copy_(0, idx, new_score.softmax(-1))
        elif rule in ("one", "two", "three"):
            steps = ("one", "two", "three").index(rule)
            for _ in range(steps):
                h, score = self.block(h, info, mode)
            depth += steps
            if steps:
                p = score.softmax(-1)
        else:
            raise ValueError(rule)
        return p.numpy(), depth.numpy(), rank.numpy()

    def dump(self):
        return {
            k.removeprefix("block."): w.tolist() for k, w in self.state_dict().items()
        }

    @classmethod
    def load(cls, record):
        net = cls()
        net.load_state_dict(
            {
                k: torch.tensor(record[k.removeprefix("block.")], dtype=torch.float64)
                for k in net.state_dict()
            }
        )
        return net.eval()


def trace(net, data, mode, rule, random_rank=None):
    sizes = []
    handle = net.block.register_forward_pre_hook(
        lambda mod, args: sizes.append(len(args[0]))
    )
    try:
        p, d, rank = net.run(data, mode, rule, random_rank)
    finally:
        handle.remove()
    assert sizes and sum(sizes) == int(d.sum())
    return p, d, rank, sizes


def train(seed, data, y, mode):
    torch.manual_seed(seed)
    net = Routes()
    optim = torch.optim.AdamW(net.parameters(), lr=0.016)
    x = tensors(data)
    target = torch.as_tensor(y, dtype=torch.long)
    assert len(y) == 16384
    losses = []
    chunks = [slice(j, j + 128) for j in range(0, len(y), 128)]
    for s in chunks:
        out = list(net.dense([a[s] for a in x], mode))
        loss = sum(F.cross_entropy(score, target[s]) for _, score in out) / 3
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(loss.item())
    features = []
    gain = []
    with torch.no_grad():
        for s in chunks:
            t = [a[s] for a in x]
            (h, first), _, (_, last) = net.dense(t, mode)
            features.append(net.features(h, first.softmax(-1), *t[2:]))
            signs = torch.cat(t[2:4], dim=1)
            seen = torch.gather(signs, 2, target[s, None, None].expand(-1, 5, 1))
            mask = (signs == seen).all(1)

            def logmass(score, match=mask):
                return torch.logsumexp(
                    score.masked_fill(~match, -torch.inf), dim=1
                ) - score.logsumexp(1)

            gain.append(logmass(last) - logmass(first))
    features = torch.cat(features)
    gain = torch.cat(gain)
    optimizer = torch.optim.AdamW(
        [*net.gate1.parameters(), *net.gate2.parameters()], lr=0.005
    )
    objective = (gain - gain.mean()) / gain.std().clamp_min(1e-8)
    gate_losses = []
    for _ in range(4):
        for s in chunks:
            loss = F.mse_loss(net.rank(features[s]), objective[s])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            gate_losses.append(loss.item())
    assert np.isfinite(losses + gate_losses).all()
    return net.eval(), {
        "loss": losses,
        "gate_loss": gate_losses,
        "train_gain": gain.mean().item(),
        "weights": net.dump(),
    }


@torch.inference_mode()
def correct(p, probes, actions, observed):
    """Update model belief over routes with the exact record of a live check."""
    posterior = torch.from_numpy(p).clone()
    a = torch.as_tensor(actions)
    tested = torch.where(a >= 0)[0]
    if len(tested):
        response = torch.as_tensor(probes)[tested, a[tested]]
        permitted = response == torch.as_tensor(observed)[tested, None]
        new = posterior[tested].masked_fill(~permitted, 0.0)
        mass = new.sum(dim=-1, keepdim=True)
        if not (mass > 0).all():
            raise ValueError("No route consistent with the observation")
        posterior[tested] = new / mass
    return posterior.numpy()
