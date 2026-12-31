"""Learn to abstain and interpolate the write using current evidence."""

import json

import numpy as np
import rtm_repair_memodaydory_mistyparkauk as b
import rtm_repair_memodaydory_pinewoodskua as u
import torch
from rtm_repair_memodaydory_pinewoodskua import a
from rtm_repair_memodaydory_pinewoodskua import forward as standard_forward
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES

SEEDS = range(328501001, 328501009)


def routes():
    return b.routes()


def sparse(z):
    return np.sign(z) * np.tanh(max(0.0, abs(z) - 0.20))


class State(u.State):
    def __init__(self, p, ar, core, w, mode, ratio):
        self.new = w if len(w) == 97 else None
        self.option = mode
        super().__init__(
            p,
            ar,
            core,
            w if self.new is None else w[:80],
            mode if self.new is None else "scalar",
            ratio,
        )

    def read(self, features):
        if self.new is None:
            return super().read(features)
        w = self.new
        f, r, p, cond = features
        info = np.array([1.0, f[0, 1], p @ p, abs(f[:, 3]).sum()])
        x = np.r_[info, f[0, 4:]]
        control = x @ w[88:96]
        autonomous = sparse(control + info[1] - 0.5)
        g = self.gain = float(autonomous if self.force is None else self.force)
        self.ratio = {
            0.0: 0.0,
            0.5: 0.5,
            1.0: 1 / (1 + np.exp(-info @ w[76:80])),
            -1.0: 1 / (1 + np.exp(info @ w[76:80])),
        }[self.control]
        raw = f @ w[:32].reshape(8, 4)
        change = g * (r @ w[48:72].reshape(6, 4))
        key = self.option
        v = self.h
        if key == "proxy":
            v = np.tanh((np.tanh(raw + change) - np.tanh(raw)) @ w[80:84])[:, None]
        if key == "reflect":
            v = -v
        if key == "shuffle":
            v = np.roll(v, 1, axis=0)
        if key == "stateless" or g == 0.0:
            v = np.zeros_like(v)
        att = np.tanh(f[:, :4] @ w[84:88])[:, None]
        v = v * att * abs(g)
        base = raw + np.broadcast_to(v, (9, 4)) @ w[32:48].reshape(4, 4)
        view = np.tanh(base + (1 + v) * change)
        score = view @ w[72:76]
        weights = p * np.exp(score - score.max())
        y = (weights / weights.sum()) @ cond
        h = np.tanh((view - np.tanh(base)) @ w[80:84])[:, None]
        h = abs(g) * h + (1 - abs(g)) * self.h / (1 + np.exp(-w[96]))
        if key in ("stateless", "proxy") or (key == "reset" and g == 0.0):
            h = np.zeros_like(h)
        return y, h, score


def forward(
    data,
    core,
    w,
    mode,
    ratio,
    trace=None,
    losses=None,
    examples=None,
    gates=None,
    pattern=None,
):
    if len(w) != 97:
        return standard_forward(
            data, core, w, mode, ratio, trace, losses, examples, gates
        )
    p, e, _, obs, masks, tabs, _, _, _ = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    result = []
    h = p.new_zeros((len(p), 9, 1))
    colsum = w[32:48].view(4, 4).sum(0)
    for t in range(20):
        mass = state * obs[:, t, None]
        z = mass.sum((1, 2, 3, 4))
        post = mass / z[:, None, None, None, None]
        c = post.sum(-1)
        now = c.sum((2, 3))
        prev = state.sum((2, 3, 4))
        avg = post[..., 1].sum(1) / c.sum(1).clamp_min(1e-100)
        delta = post[..., 1] / c.clamp_min(1e-100) - avg[:, None]
        signs = (c * delta * (2 * avg[:, None] - 1)).sum((2, 3)) / now.clamp_min(1e-100)
        power = (c * delta.square()).sum((2, 3)) / now.clamp_min(1e-100)
        v = post[:, :, 0] + torch.where(
            masks[:, t, None, :, None], post[:, :, 1].flip(-1), post[:, :, 1]
        )
        mass_answer = v.flatten(2) @ tabs[:, t]
        cond = mass_answer / now.clamp_min(1e-100)[..., None]
        base = mass_answer.sum(1, keepdim=True)
        features = torch.cat(
            [
                torch.stack(
                    [
                        torch.ones_like(now),
                        (2 * z[:, None] - 1).expand_as(now),
                        now,
                        now - prev,
                    ],
                    2,
                ),
                base.expand_as(cond),
            ],
            2,
        )
        relation = torch.cat([signs[..., None], power[..., None], cond - base], 2)
        relation = relation / (0.0001 + relation.square()).sqrt()
        info = features[:, 0].clone()
        info[:, 2] = now.square().sum(1)
        info[:, 3] = (now - prev).abs().sum(1)
        control = info @ w[88:96]
        control = control + info[:, 1] - 0.5
        gain = control.sign() * (control.abs() - 0.20).clamp_min(0.0).tanh()
        if pattern is not None:
            plan = pattern[:, t]
            gain = torch.where(plan == 2.0, gain, plan)
        if gates is not None:
            gates.append(gain)
        linear = features @ w[:32].view(8, 4)
        change = gain[:, None, None] * (relation @ w[48:72].view(6, 4))
        v = h
        if mode == "proxy":
            v = (
                (((linear + change).tanh() - linear.tanh()) @ w[80:84])
                .tanh()
                .unsqueeze(-1)
            )
        if mode == "reflect":
            v = -v
        if mode == "shuffle":
            v = v.roll(1, 1)
        if mode == "stateless":
            v = torch.zeros_like(h)
        v = (
            v
            * (features[:, :, :4] @ w[84:88]).tanh().unsqueeze(-1)
            * gain.abs()[:, None, None]
        )
        raw = linear + v * colsum
        view = (raw + (1 + v) * change).tanh()
        tilt = (view @ w[72:76]).exp()
        if losses is not None:
            losses.append(-z.log().mean())
        factor = tilt / (tilt * now).sum(1, keepdim=True)
        ans = ((now * factor)[:, :, None] * cond).sum(1)
        result.append(ans)
        new = ((view - raw.tanh()) @ w[80:84]).tanh().unsqueeze(-1)
        weight = gain.abs()[:, None, None]
        h = weight * new + (1 - weight) * h * w[96].sigmoid()
        if mode in ("stateless", "proxy"):
            h = torch.zeros_like(h)
        if mode == "reset":
            h = h * (gain != 0)[:, None, None]
        info = torch.stack(
            (
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - prev).abs().sum(1),
            ),
            1,
        )
        forget = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
            :, None, None, None, None
        ]
        alpha = (info @ w[76:80]).sigmoid()[:, None]
        fraction = {0.0: 0.0, 0.5: 0.5, 1.0: alpha, -1.0: 1 - alpha}[ratio]
        carried = post * (1 + fraction * (factor - 1))[:, :, None, None, None]
        u = (1 - forget) * carried + forget * carried.sum(1, keepdim=True) * prior
        v = 0.9 * u + 0.05 * (u[:, :, :, GROUP[1]] + u[:, :, :, GROUP[2]])
        history = e[:, t + 2 : t + 5, 40].flip(-1)
        r = scale * p.new_tensor(SIDES)[None, :, None] * p.new_tensor([1.0, -1.0])
        l = lag * torch.cat([history, -history], 1)
        rho = (
            0.16
            + torch.cat([r.expand(len(p), 3, 2), l[..., None].expand(-1, -1, 2)], 1)[
                ..., None, None
            ]
        )
        state = ((1 + rho) * v + (1 - rho) * v.flip(-1)) * 0.5
        if trace is not None:
            trace.append((state[0].numpy(), h[0].numpy(), ans[0].numpy()))
    return torch.stack(result, 1)


def train(first, coef, n=8):
    return b.train(first, coef, n, compute=forward)


class Factor(b.Factor):
    engine = State

    def __init__(self, *args):
        super().__init__(*args)
        self.stored = []

    def step(self, t, obs, bank, pred):
        super().step(t, obs, bank, pred)
        self.stored.append(float(abs(bank["memory"].h).max()))

    def finish(self, out, rows):
        super().finish(out, rows)
        out["stored"] = self.stored


def run(*args, **kw):
    return u.run(
        *args,
        **(
            {"observer": Factor, "paths_fn": routes, "cls": State, "execute": forward}
            | kw
        ),
    )


def study(seeds):
    return a.study(
        seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
