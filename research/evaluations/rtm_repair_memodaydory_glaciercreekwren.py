"""Fit a five-parameter revision readout without feeding back its own scores."""

import json
from copy import deepcopy

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as a
import rtm_repair_memodaydory_opalharborrail as compact
import torch
from rtm_repair_memodaydory_eveningcoastlark import groups, keep, read
from rtm_repair_memodaydory_olivecliffskua import sparse
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES, check_grad
from rtm_repair_memodaydory_starlingwoodlark import like

SEEDS = range(334901001, 334901009)
FLOOR = compact.FLOOR
PATHS = {
    k: (t.replace("tiny_", "five_"), mode, 0.0)
    if t.startswith("tiny_")
    else (t, mode, ratio)
    for k, (t, mode, ratio) in compact.PATHS.items()
}
for key, tag in (
    ("plain", "memory"),
    ("plain_proxy", "newcalc"),
    ("plain_local", "local"),
    ("cut_trained", "nofeed"),
    ("plain_disable", "disable"),
):
    PATHS[key] = compact.PATHS[tag]


class State(compact.State):
    def __init__(self, p, ar, core, w, mode, ratio):
        self.five = len(w) == 5
        super().__init__(p, ar, core, w, "scalar" if self.five else mode, ratio)
        if self.five:
            assert ratio == 0.0
            self.option = mode
            self.small = w

    def see(self, row, mask, pack):
        if not self.five:
            return super().see(row, mask, pack)
        w = self.small
        mass = self.p * like(row, mask)[None]
        self.evidence = mass.sum()
        post = mass / self.evidence
        old = self.p.sum((1, 2, 3))
        now = post.sum((1, 2, 3))
        self.belief = groups(now)
        d = now - old
        size = abs(d).sum()
        direction = d / (FLOOR + size)
        decay = 1 / (1 + np.exp(-w[4]))
        key = self.option
        v = self.h[:, 0]
        if key == "proxy":
            delta = old - MASS
            v = decay * delta / (FLOOR + abs(delta).sum())
        if key == "local":
            v = decay * direction
        if key == "reflect":
            v = -v
        if key == "stateless":
            v = np.zeros_like(v)
        self.signal = float(v @ direction)
        info = np.array([1.0, 2 * self.evidence - 1, now @ now, size])
        self.gain = float(sparse(info @ w[:4] + info[1] - 0.5))
        self.ratio = 0.0
        score = 4 * self.gain * v
        weighted = post * np.exp(score - score.max())[:, None, None, None]
        weighted /= weighted.sum()
        y = read(weighted.sum(0), mask, pack)
        self.h = decay * self.h + (1 - decay) * direction[:, None]
        if key in ("stateless", "local", "proxy") or (
            key == "reset" and self.gain == 0
        ):
            self.h.fill(0)
        fade = self.fade * keep("adjust", self.weights, old, now, self.evidence)
        z = post
        step = np.eye(9) * (1 - fade) + fade * MASS[:, None]
        u = np.einsum("ij,jhgm->ihgm", step, z)
        v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
        self.history.append(2 * int(row[6]) - 1)
        f = np.array(
            [[0.42 - 0.5 * self.scale * s, 0.42 + 0.5 * self.scale * s] for s in SIDES]
            + [
                [0.42 - 0.5 * self.lag * i * self.history[-1 - j]] * 2
                for i in (1, -1)
                for j in range(3)
            ]
        )[:, :, None, None]
        self.p = (1 - f) * v + f * v[..., ::-1]
        assert (
            abs(self.p.sum() - 1) < 1e-10
            and self.p.min() >= 0
            and abs(y.sum() - 1) < 1e-10
        )
        return y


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
    if len(w) == 5:
        assert ratio == 0.0
        w = torch.cat((w.new_zeros(4), w))
    return compact.forward(
        data, core, w, mode, ratio, trace, losses, examples, gates, pattern
    )


@torch.enable_grad()
def fit(data, core, mode, compute=forward):
    w = 0.2 * torch.sin(1.7 * torch.arange(1, 98, dtype=torch.float64))
    w[76:80] = 0.0
    w[84] = 0.6
    w[88] = 0.7
    w[96] = 1.5
    w = torch.cat((w[88:92], w[96:]))
    w.requires_grad_()
    opt = torch.optim.Adam([w], lr=0.03)
    curve = []

    def loss(params):
        parts = []
        y = compute(data, core, params, mode, 0.0, losses=parts, pattern=pattern)
        b = (y - data[-1]).square().sum(-1)
        return b.mean() + 0.25 * torch.stack(parts).mean() + 0.5 * b[:, 10:14].mean()

    for epoch in range(24):
        pattern = a.r.b.plan(len(data[0]), epoch)
        opt.zero_grad()
        value = loss(w)
        value.backward()
        opt.step()
        curve.append(value.item())
    return w.detach().numpy().copy(), curve, check_grad(loss, w)


def train(first, coef, n=8):
    models, curves = compact.train(first, coef, n)
    data = a.model.matched(first, coef, n)
    curves["five"] = {}
    for tag, mode in (
        ("gated", "scalar"),
        ("newcalc", "proxy"),
        ("baseonly", "stateless"),
        ("local", "local"),
    ):
        w, curve, err = fit(data, models["adjust"], mode, forward)
        models["five_" + tag] = w
        curves["five"][tag] = [curve, err]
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
    decay = 1 / (1 + np.exp(-models["five_gated"][4]))
    outside = deepcopy(g)
    bank = np.zeros(9)
    for entry in seq:
        obs = entry[:3]
        deleted = deepcopy(g)
        deleted.h.fill(0)
        y0 = deleted.see(*obs)
        answer = g.see(*obs)
        assert abs(entry[3]["disable"] - entry[3]["adjust"]).max() < 1e-10
        assert a.q.rank(entry[3]["disable"]) == a.q.rank(entry[3]["adjust"])
        assert np.array_equal(g.p, deleted.p) and np.array_equal(
            answer, entry[3]["nofeed"]
        )
        assert np.array_equal(y0, entry[3]["disable"])
        assert a.snapshot(g, answer, g.h) == entry[4]
        assert abs(g.h).sum() <= 1.0 + 1e-10
        outside.h = bank[:, None].copy()
        joint = outside.p * like(obs[0], obs[1])[None]
        d = (joint / joint.sum()).sum((1, 2, 3)) - outside.p.sum((1, 2, 3))
        direction = d / (FLOOR + np.abs(d).sum())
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
