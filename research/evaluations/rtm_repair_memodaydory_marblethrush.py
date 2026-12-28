"""Learn relation feedback from observed joint tool outcomes, holding traces fixed."""

import json

import numpy as np
import rtm_repair_memodaydory_russetdove as c
import torch

b = c.b
SEEDS = range(94101001, 94101005)


def compress(net, dev, record):
    mass = b.e.posterior(net, record)[1]
    value = b.t.target(net, dev.task)
    den = mass.reshape(-1, 6, 16).sum(1)
    num = (mass[:, :, None] * value).reshape(-1, 6, 16, 4).sum(1)
    return b.vec(den), b.vec(num)


def likelihood(z, den, num):
    p = ((1 + b.vec(b.f.S)[None] * z[:, None]) / 2).prod(2)
    return (p[:, :, None] * num).sum(1) / (p * den).sum(1, keepdim=True)


def group(suite, rng):
    wires = b.links(rng)
    u, v = b.PATHS[int(rng.integers(len(b.PATHS)))]
    old, g, first = b.past(rng, wires, u, v)
    rec = b.execute(old, first, first.j)
    past, _ = b.i.inputs(rng, g)
    sign = (b.trunk(suite.base, past)[:, -1] @ suite.decoders[0]).sign().numpy()
    w = b.s.trust(suite.model, suite.kernel, rec, sign)
    dev, obs, r = b.future(rng, wires, v, 128)
    log = b.execute(dev, r, r.j)
    x, _ = b.i.inputs(rng, obs)
    h = b.trunk(suite.base, x)
    rel = b.vec(np.tile(w @ b.f.R, (len(x), 1)))
    target = suite.rho * rel * b.vec(obs)
    den, num = compress(suite.model, dev, log)
    # Only the observed pair is a training label. No kind, fault or wiring labels.
    truth = b.c.query(dev, dev.task)[0]
    return h, rel, target, den, num, b.vec(truth.prod(-1))


class Outcomes(c.Centered):
    modes = ("both", "residual", "post", "direct", "imitate")

    def state(self, h, r, A, mode, external=False):
        if mode == "direct":
            z = h[:, -1] @ A.T
            return torch.cat((z * r, z.tanh() * r), 1)
        return super().state(h, r, A, "both" if mode == "imitate" else mode, external)

    def read(self, x, y, B):
        if isinstance(B, tuple):
            return (x @ B[0]).tanh()
        return super().read(x, y, B)

    def train(self, rng):
        data = [group(self, rng) for _ in range(32)]
        h, r, target, den, num, obs = [torch.cat(t) for t in zip(*data, strict=True)]
        plain = self.signal(h)
        batches = torch.as_tensor(rng.integers(len(h), size=(128, 64)))
        init = b.vec(rng.normal(0, 0.08, (8, 4)))
        for mode in self.modes:
            A = init.T.clone().contiguous().requires_grad_()
            B = init.clone().requires_grad_()
            opt = torch.optim.Adam([A, B], lr=0.035)
            for ix in batches:
                opt.zero_grad(set_to_none=True)
                state = self.state(h[ix], r[ix], A, mode)
                z = self.read(state, plain[ix], (B,) if mode == "direct" else B)
                if mode == "imitate":
                    loss = (z - target[ix]).square().mean()
                else:
                    mean = likelihood(z, den[ix], num[ix])
                    loss = -torch.log((1 + obs[ix] * mean) / 2).mean()
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
            self.params[mode] = (
                A.detach(),
                (B.detach(),) if mode == "direct" else B.detach(),
            )


def study(seeds=SEEDS):
    return c.study(seeds, Outcomes)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
