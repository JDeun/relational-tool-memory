"""Route evidence by agreement between prior and current hypothesis revisions."""

import json
from copy import deepcopy

import numpy as np
import rtm_repair_memodaydory_cloudwoodpiper as base
import rtm_repair_memodaydory_cobaltpondlark as a
import torch
from rtm_repair_memodaydory_olivecliffskua import sparse
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES
from rtm_repair_memodaydory_starlingwoodlark import like

SEEDS = range(334501001, 334501009)
PATHS = {
    k: (
        ("align_" + tag if tag in ("gated", "newcalc", "baseonly") else tag),
        mode,
        ratio,
    )
    for k, (tag, mode, ratio) in base.PATHS.items()
}
PATHS.update(
    original=("gated", "original_scalar", 1.0),
    original_calc=("newcalc", "original_proxy", 1.0),
    trust_only=("align_gated", "trust_only", 1.0),
    write_only=("align_gated", "write_only", 1.0),
    matched=("align_gated", "proxy", 1.0),
)


class State(a.r.State):
    def __init__(self, p, ar, core, w, mode, ratio):
        self.active = not mode.startswith("original_")
        super().__init__(p, ar, core, w, mode.removeprefix("original_"), ratio)

    def read(self, features):
        if self.new is None or not self.active:
            return super().read(features)
        w = self.new
        f, r, p, cond = features
        info = np.array([1.0, f[0, 1], p @ p, abs(f[:, 3]).sum()])
        x = np.r_[info, f[0, 4:]]
        key = self.option
        d = f[:, 3]
        u = d / (0.02 + abs(d).sum())
        decay = 1 / (1 + np.exp(-w[96]))
        v = self.h[:, 0]
        if key == "proxy":
            raw_proxy = p - d - np.asarray(MASS)
            v = decay * raw_proxy / (0.02 + abs(raw_proxy).sum())
        if key == "stateless":
            v = np.zeros_like(v)
        if key == "reflect":
            v = -v
        signal = self.signal = float(v @ u)
        self.direction = u
        beta = 0.0 if key == "write_only" else w[84]
        gamma = 0.0 if key == "trust_only" else w[85]
        control = x @ w[88:96] + 4 * beta * signal
        autonomous = sparse(control + info[1] - 0.5)
        g = self.gain = float(autonomous if self.force is None else self.force)
        alpha = info @ w[76:80] + 4 * gamma * signal
        self.ratio = {
            0.0: 0.0,
            0.5: 0.5,
            1.0: 1 / (1 + np.exp(-alpha)),
            -1.0: 1 / (1 + np.exp(alpha)),
        }[self.control]
        raw = f @ w[:32].reshape(8, 4)
        change = g * (r @ w[48:72].reshape(6, 4))
        view = np.tanh(raw + change)
        score = view @ w[72:76]
        weights = p * np.exp(score - score.max())
        y = (weights / weights.sum()) @ cond
        h = decay * self.h + (1 - decay) * u[:, None]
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
    if mode.startswith("original_") or len(w) != 97:
        return a.r.forward(
            data,
            core,
            w,
            mode.removeprefix("original_"),
            ratio,
            trace,
            losses,
            examples,
            gates,
        )
    p, e, _, obs, masks, tabs, _, _, _ = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    result = []
    h = p.new_zeros((len(p), 9, 1))
    decay = w[96].sigmoid()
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
        d = now - prev
        direction = d / (0.02 + d.abs().sum(1, keepdim=True))
        v = h[:, :, 0]
        if mode == "proxy":
            raw_proxy = prev - p.new_tensor(MASS)
            v = decay * raw_proxy / (0.02 + raw_proxy.abs().sum(1, keepdim=True))
        if mode == "stateless":
            v = torch.zeros_like(v)
        if mode == "reflect":
            v = -v
        signal = (v * direction).sum(1)
        beta = 0.0 if mode == "write_only" else w[84]
        gamma = 0.0 if mode == "trust_only" else w[85]
        control = info @ w[88:96] + 4 * beta * signal
        control = control + info[:, 1] - 0.5
        gain = control.sign() * (control.abs() - 0.20).clamp_min(0.0).tanh()
        if pattern is not None:
            plan = pattern[:, t]
            gain = torch.where(plan == 2.0, gain, plan)
        if gates is not None:
            gates.append(gain)
        linear = features @ w[:32].view(8, 4)
        change = gain[:, None, None] * (relation @ w[48:72].view(6, 4))
        view = (linear + change).tanh()
        tilt = (view @ w[72:76]).exp()
        if losses is not None:
            losses.append(-z.log().mean())
        factor = tilt / (tilt * now).sum(1, keepdim=True)
        ans = ((now * factor)[:, :, None] * cond).sum(1)
        result.append(ans)
        h = decay * h + (1 - decay) * direction[:, :, None]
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
        alpha = ((info @ w[76:80]) + 4 * gamma * signal).sigmoid()[:, None]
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
    models, curves = a.r.train(first, coef, n)
    data = a.model.matched(first, coef, n)
    curves["agreement"] = {}
    for tag, mode in (
        ("gated", "scalar"),
        ("newcalc", "proxy"),
        ("baseonly", "stateless"),
    ):
        w, curve, err = a.r.b.fit(data, models["adjust"], mode, forward)
        models["align_" + tag] = w
        curves["agreement"][tag] = [curve, err]
    return models, curves


def readers(ar, p, models, full):
    bank = a.model.make_bank(p, ar, models, PATHS, State)
    bank["calibrated"] = a.model.Adjust(p, ar, models["calibrated"], "adjust")
    return a.view(bank, full)


def play(ar, p, models, stream, full):
    bank = readers(ar, p, models, full)
    entries = []
    control = []
    for obs in stream:
        pred = {k: g.see(*obs) for k, g in bank.items()}
        current = bank["memory"]
        entries.append((*obs, pred, a.snapshot(current, pred["memory"], current.h)))
        control.append((float(current.gain), current.belief.copy()))
    return entries, control


def intervention(p, ar, models, entries, t):
    names = (
        "erase_once",
        "erase_future",
        "erase_after",
        "erase_next_once",
        "reverse_once",
    )
    w, mode, ratio = PATHS["memory"]
    bank = {k: State(p, ar, models["adjust"], models[w], mode, ratio) for k in names}
    for j, e in enumerate(entries):
        for k, g in bank.items():
            if t >= 0 and j == t:
                if k in ("erase_once", "erase_future"):
                    g.h.fill(0)
                if k == "reverse_once":
                    g.h *= -1
            if t >= 0 and j > t and k in ("erase_future", "erase_after"):
                g.h.fill(0)
            if t >= 0 and j == t + 1 and k == "erase_next_once":
                g.h.fill(0)
            y = g.see(*e[:3])
            if t < 0 or j < t or (j == t and k in ("erase_next_once", "erase_after")):
                assert np.array_equal(y, e[3]["memory"])
            e[3][k] = y


def restoration(ar, flips, coef, models, seq):
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    old = [e[4] for e in seq]
    fixed = a.recover(clean, coef, models, True, seq, PATHS, State)
    assert old == a.recover(ar, coef, models, False, seq, PATHS, State)
    assert fixed == a.recover(clean, coef, models, True, seq, PATHS, State)
    return sum(
        a.q.rank(np.frombuffer(u[1])) != a.q.rank(np.frombuffer(v[1]))
        for u, v in zip(old, fixed, strict=True)
    )


def trial(ar, p, models, baseline, checks, details, selector, transform=None):
    stream = list(baseline)
    if details:
        t, _actions, pred, _values, _mass = details
        bit, stream[t] = checks[selector]
    entries, control = play(ar, p, models, stream, selector == "calculator")
    if details and selector == "calculator":
        assert abs(entries[t][3][selector] - pred[selector][0][bit][1]).max() < 1e-10
    return entries, control


def track(seq, g, models):
    sequence = []
    decay = 1 / (1 + np.exp(-models["align_gated"][96]))
    outside = deepcopy(g)
    bank = np.zeros(9)
    for entry in seq:
        obs = entry[:3]
        deleted = deepcopy(g)
        deleted.h.fill(0)
        y0 = deleted.see(*obs)
        answer = g.see(*obs)
        assert a.snapshot(g, answer, g.h) == entry[4]
        assert abs(g.h).sum() <= 1.0 + 1e-10
        outside.h = bank[:, None].copy()
        joint = outside.p * like(obs[0], obs[1])[None]
        d = (joint / joint.sum()).sum((1, 2, 3)) - outside.p.sum((1, 2, 3))
        direction = d / (0.02 + np.abs(d).sum())
        u = outside.see(*obs)
        bank = decay * bank + (1 - decay) * direction
        err = max(
            abs(answer - u).max(),
            abs(bank - g.h[:, 0]).max(),
            abs(outside.p - g.p).max(),
        )
        assert err < 1e-10 and a.q.rank(answer) == a.q.rank(u)
        outside.h.fill(0)
        entry[3]["external_trace"] = u
        entry[3]["fresh_zero"] = y0
        sequence.append(
            [
                float(z)
                for z in (
                    g.signal,
                    g.gain,
                    deleted.gain,
                    g.ratio,
                    deleted.ratio,
                    abs(g.p - deleted.p).sum() / 2,
                    abs(answer - y0).max(),
                    err,
                )
            ]
        )
    return {"trace": sequence}


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    select=a.choose,
    allow=a.surprise,
    transform=None,
    observer=None,
    acquire=a.observations,
    **kw,
):
    pattern, ar, logs, p, base, checks, details = acquire(
        seed, k, kind, interrupt, coef, flips, models, select, allow
    )
    t, actions, _forecasts, _values, _mass = details or (
        -1,
        {key: -1 for key in a.PICKS},
        {},
        {},
        None,
    )
    seq, control = trial(ar, p, models, base, checks, details, "calculator", transform)
    secondary, _ = trial(ar, p, models, base, checks, details, "memory", transform)
    skip, _ = play(ar, p, models, base, False)
    for j, (e, f, b) in enumerate(zip(seq, secondary, skip, strict=True)):
        for key in a.READERS:
            if j < t or actions["calculator"] == actions["memory"]:
                assert np.array_equal(e[3][key], f[3][key])
            if j < t or t < 0:
                assert np.array_equal(e[3][key], b[3][key])
            e[3]["other_" + key] = f[3][key]
            e[3]["skip_" + key] = b[3][key]
    intervention(p, ar, models, seq, t)
    revised = restoration(ar, flips, coef, models, seq)
    error = a.duplicate(p, ar, seq, models, PATHS, forward)
    g = readers(ar, p, models, False)["memory"]
    detail = track(seq, g, models)
    routes = {tag: (0, tag) for tag in seq[0][3]}
    out, rows = a.score([(logs, seq)], routes)
    windows = {
        "before": rows if t < 0 else rows[:t],
        "at": rows[t : t + 1] if t >= 0 else [],
        "next4": rows[t + 1 : t + 5] if t >= 0 else [],
        "later": rows[t + 1 :] if t >= 0 else [],
        "after": rows[t:] if t >= 0 else [],
    }
    for tag, part in windows.items():
        out[tag] = a.q.a.summary(part, tuple(routes)) if part else None
    out.update(
        detail=detail,
        gain=[g for g, _ in control],
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=a.classify(flips),
        pivot=t,
        actions=actions,
        error=error,
        revised=revised,
    )
    out["cause"] = a.evaluate([v[1] for v in control][1:], pattern[4:23])
    out["_pending"] = a.pending(p, ar, seq)
    return out


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
