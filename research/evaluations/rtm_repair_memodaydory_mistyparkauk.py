"""Fit the write projection and reuse strength through a full gap."""

import json

import numpy as np
import rtm_repair_memodaydory_pinewoodskua as u
import rtm_repair_memodaydory_sandlakehawk as challenge
import torch
from rtm_repair_memodaydory_pinewoodskua import a
from rtm_repair_memodaydory_pinewoodskua import forward as standard_forward
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES, check_grad

SEEDS = range(328301001, 328301009)


def routes():
    paths = u.routes()
    paths["old"] = ("old", "scalar", 1.0)
    paths["newcalc"] = ("newcalc", "proxy", 1.0)
    paths["baseonly"] = ("baseonly", "stateless", 1.0)
    for k in ("reflect", "shuffle", "reset"):
        paths[k] = ("gated", k, 1.0)
    return paths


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
        autonomous = np.tanh(control)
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
        v = v * att
        base = raw + np.broadcast_to(v, (9, 4)) @ w[32:48].reshape(4, 4)
        view = np.tanh(base + (1 + v) * change)
        score = view @ w[72:76]
        weights = p * np.exp(score - score.max())
        y = (weights / weights.sum()) @ cond
        h = np.tanh((view - np.tanh(base)) @ w[80:84])[:, None]
        if g == 0.0:
            h = self.h / (1 + np.exp(-w[96]))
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
        gain = control.tanh()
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
            * (gain != 0)[:, None, None]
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
        h = torch.where((gain == 0)[:, None, None], h * w[96].sigmoid(), new)
        if mode in ("stateless", "proxy"):
            h = torch.zeros_like(h)
        if mode == "reset":
            h = new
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


def plan(n, epoch):
    result = torch.full((n, 20), 2.0, dtype=torch.float64)
    for i in range(n):
        if (epoch + i) % 2:
            continue
        j = (epoch // 2 + i // 2) % 6
        d = (1, 3, 6)[j // 2]
        result[i, : 10 - d] = 1.0
        result[i, 10 - d : 10] = 0.0
        result[i, 10:14] = 1.0 if j % 2 == 0 else -1.0
    return result


@torch.enable_grad()
def fit(data, core, mode, compute=forward):
    w = 0.2 * torch.sin(1.7 * torch.arange(1, 98, dtype=torch.float64))
    w[76:80] = 0.0
    w[84] = 0.6
    w[88] = 0.7
    w[96] = 1.5
    w.requires_grad_()
    opt = torch.optim.Adam([w], lr=0.03)
    curve = []

    def loss(params):
        parts = []
        y = compute(data, core, params, mode, 1.0, losses=parts, pattern=pattern)
        b = (y - data[-1]).square().sum(-1)
        return b.mean() + 0.25 * torch.stack(parts).mean() + 0.5 * b[:, 10:14].mean()

    for epoch in range(24):
        pattern = plan(len(data[0]), epoch)
        opt.zero_grad()
        value = loss(w)
        value.backward()
        opt.step()
        curve.append(value.item())
    return w.detach().numpy().copy(), curve, check_grad(loss, w)


def train(first, coef, n=8, compute=forward):
    models, curves = u.train(first, coef, n)
    models["old"] = models["gated"]
    data = a.matched(first, coef, n)
    curves["recall"] = {}
    for key, mode in (
        ("gated", "scalar"),
        ("newcalc", "proxy"),
        ("baseonly", "stateless"),
    ):
        models[key], curve, error = fit(data, models["adjust"], mode, compute)
        curves["recall"][key] = [curve, error]
    return models, curves


class Factor(challenge.Factor):
    engine = State

    def __init__(self, p, ar, models, bank):
        self.prefix = {}
        for d in challenge.GAPS:
            for k, tag in (("memory", "memory"), ("calculator", "newcalc")):
                w, mode, ratio = routes()[tag]
                self.prefix[d, k] = self.engine(
                    p, ar, models["adjust"], models[w], mode, ratio
                )
        self.live = {}
        self.saved = {}
        self.distance = {k: [] for k, *_ in challenge.labels()}
        self.gains = []

    def step(self, t, obs, bank, pred):
        self.gains.append(bank["memory"].gain)
        super().step(t, obs, bank, pred)

    def finish(self, out, rows):
        super().finish(out, rows)
        assert np.max(abs(np.asarray(out["gains"]) - self.gains)) < 1e-10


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
