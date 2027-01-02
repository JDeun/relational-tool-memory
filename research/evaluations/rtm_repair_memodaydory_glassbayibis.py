"""Carry the previous mode as a shared factor of cause and wiring for one transition."""

import json
from copy import deepcopy

import numpy as np
import rtm_repair_memodaydory_glaciercreekwren as prior
import torch
from rtm_repair_memodaydory_eveningcoastlark import answers
from rtm_repair_memodaydory_glaciercreekwren import (
    GROUP,
    MASS,
    SIDES,
    a,
    groups,
    keep,
    like,
    read,
)

SEEDS = range(338301001, 338301009)
PATHS = prior.PATHS.copy()
for key in (
    "memory",
    "disable",
    "reflect",
    "nofeed",
    "neither",
    "reset",
    "newcalc",
    "baseonly",
):
    PATHS["old_" + key] = PATHS.pop(key)
for key, name in {
    "memory": "full",
    "disable": "off",
    "reflect": "reverse",
    "newcalc": "thin",
    "half": "half",
}.items():
    PATHS[key] = ("adjust", "factor_" + name, 0.0)
# The scoring contract uses the first path as the reference.
PATHS = {"memory": PATHS["memory"], **PATHS}
train = prior.train


def conditional(v):
    mass = v.sum(-1, keepdims=True)
    return np.divide(v, mass, where=mass > 0, out=np.full_like(v, 1.0 / v.shape[-1]))


def neutral(u):
    return u.sum(-1, keepdims=True) * conditional(u.sum(0))


def intervene(u, ratio):
    if ratio == 1:
        return u
    c = neutral(u)
    if ratio < 0:
        # Reverse at the largest common magnitude up to one that preserves positivity.
        d = u - c
        bound = np.divide(c, d, where=d > 0, out=np.ones_like(c))
        ratio = -np.minimum(1.0, bound.min((0, 3), keepdims=True)) * (1.0 - 1e-13)
        return np.maximum(0.0, c + ratio * d)
    return ratio * u + (1.0 - ratio) * c


class State:
    def __init__(self, p, ar, core, w, mode, ratio):
        self.key = mode.removeprefix("factor_")
        self.core = core
        self.w = w
        self.scale, self.lag, self.fade = np.array([0.8, 0.8, 0.5]) / (
            1 + np.exp(-core[:3])
        )
        self.history = [2 * int(b) - 1 for _, _, b in ar]
        x = MASS[:, None, None] * p.sum(1)[None]
        self.h = conditional(p.transpose(0, 2, 1))
        self.thin = self.key == "thin"
        self.p = x if self.thin else x[..., None] * np.eye(2)
        self.forced = None

    def trust(self, info, x, y):
        return {"full": 1.0, "thin": 0.0, "off": 0.0, "reverse": -1.0, "half": 0.5}[
            self.key
        ]

    def observe(self, L):
        if self.thin:
            old = self.p.sum((1, 2))
            v = self.h * L
            mass = self.p * v.sum(-1)
            marginal = self.p.sum(0)[..., None] * v
        else:
            old = self.p.sum((1, 2, 3))
            # Contract wiring first. Never form the 9 by 2 by 2 by 10 joint.
            d = np.einsum("rsg,rmg->rms", self.h, L)
            mass = (self.p * d).sum(-1)
            marginal = (self.p.sum(0) @ self.h) * L
        self.evidence = mass.sum()
        assert self.evidence > 0
        x = mass / self.evidence
        return old, x, marginal / self.evidence

    def see(self, row, mask, pack):
        old, x, q = self.observe(like(row, mask).transpose(0, 2, 1))
        now = x.sum((1, 2))
        self.belief = groups(now)
        ans = read(q.transpose(0, 2, 1), mask, pack)
        y = conditional(q)
        info = np.array([1.0, 2 * self.evidence - 1, now @ now, abs(now - old).sum()])
        self.gain = float(
            self.trust(info, x, y) if self.forced is None else self.forced
        )
        self.forced = None
        fade = self.fade * keep("adjust", self.core, old, now, self.evidence)
        z = (1 - fade) * x + fade * MASS[:, None, None] * x.sum(0)
        y = 0.9 * y + 0.05 * (y[..., GROUP[1]] + y[..., GROUP[2]])
        self.history.append(2 * int(row[6]) - 1)
        flip = np.array(
            [[0.42 - 0.5 * self.scale * s, 0.42 + 0.5 * self.scale * s] for s in SIDES]
            + [
                [0.42 - 0.5 * self.lag * i * self.history[-1 - j]] * 2
                for i in (1, -1)
                for j in range(3)
            ]
        )
        t = np.where(
            np.eye(2, dtype=bool), 1 - flip[..., None, None], flip[..., None, None]
        )
        u = z[:, :, None, :] * t
        if self.thin:
            self.p = u.sum(-1)
            self.h = conditional(u.sum(0) @ y)
        else:
            self.p = intervene(u, self.gain)
            self.h = y
        assert self.p.size + self.h.size == (76 if self.thin else 112)
        assert (
            self.p.min() >= 0
            and abs(self.p.sum() - 1) < 1e-10
            and abs(ans.sum() - 1) < 1e-10
        )
        return ans


def make(p, ar, core, w, mode, ratio, cls=State):
    return (cls if mode.startswith("factor_") else prior.State)(
        p, ar, core, w, mode, ratio
    )


def constant(w, mode, info, x, y):
    return {"full": 1.0, "thin": 0.0, "off": 0.0, "half": 0.5, "reverse": -1.0}[mode]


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
    gate=constant,
):
    if not mode.startswith("factor_"):
        return prior.forward(
            data, core, w, mode, ratio, trace, losses, examples, gates, pattern
        )
    # Independent reference for verification and differentiation only. The dense
    # reconstruction below is excluded from the persistent-state counts.
    mode = mode.removeprefix("factor_")
    p, e, _, obs, masks, tabs, _, _, _ = data
    probs = p.new_tensor(MASS)
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    state = p[:, None] * probs[None, :, None, None, None]
    out = []
    for t in range(20):
        before = state.sum((2, 3, 4))
        mass = state * obs[:, t, None]
        z = mass.sum((1, 2, 3, 4))
        post = mass / z[:, None, None, None, None]
        q = post.sum(1)
        x = post.sum(3)
        now = x.sum((2, 3))
        ans = answers(q, masks[:, t], tabs[:, t])
        out.append(ans)
        y = q.transpose(-1, -2)
        denom = y.sum(-1, keepdim=True)
        y = torch.where(denom > 0, y / denom.clamp_min(1e-100), 0.1)
        info = torch.stack(
            (
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - before).abs().sum(1),
            ),
            1,
        )
        trust = gate(w, mode, info, x, y)
        if losses is not None:
            losses.append(-z.log().mean())
        if gates is not None:
            gates.append(trust)
        forget = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[:, None, None, None]
        postx = (1 - forget) * x + forget * probs[None, :, None, None] * x.sum(
            1, keepdim=True
        )
        moved = 0.9 * y + 0.05 * (y[..., GROUP[1]] + y[..., GROUP[2]])
        history = e[:, t + 2 : t + 5, 40].flip(-1)
        r = scale * p.new_tensor(SIDES)[None, :, None] * p.new_tensor([1.0, -1.0])
        l = lag * torch.cat([history, -history], 1)
        flip = 0.42 - 0.5 * torch.cat(
            [r.expand(len(p), 3, 2), l[..., None].expand(-1, -1, 2)], 1
        )
        source = torch.stack(
            (
                postx[..., 0] * (1 - flip),
                postx[..., 1] * flip,
                postx[..., 0] * flip,
                postx[..., 1] * (1 - flip),
            ),
            -1,
        )
        u = source.reshape(len(p), 9, 2, 2, 2)
        frac = u.sum(1)
        base = (
            u.sum(-1, keepdim=True)
            * (frac / frac.sum(-1, keepdim=True).clamp_min(1e-100))[:, None]
        )
        if mode == "reverse":
            d = u - base
            limits = torch.where(d > 0, base / d.clamp_min(1e-100), 1.0)
            trust = -limits.amin((1, 4), keepdim=True).clamp_max(1.0) * (1.0 - 1e-13)
        if torch.is_tensor(trust) and trust.ndim == 1:
            trust = trust[:, None, None, None, None]
        update = (trust * u + (1 - trust) * base).clamp_min(0.0)
        state = torch.einsum("birmk,brkg->birgm", update, moved)
        if trace is not None:
            trace.append((update[0].numpy(), moved[0].numpy(), ans[0].numpy()))
    return torch.stack(out, 1)


def track(seq, g, models, ar, p, paths):
    measures = []
    for j, entry in enumerate(seq):
        obs = entry[:3]
        alt = deepcopy(g)
        alt.forced = 0.0
        same = alt.see(*obs)
        ans = g.see(*obs)
        assert a.snapshot(g, ans, g.h) == entry[4]
        assert abs(ans - same).max() < 1e-10
        # Two factors with the same two marginals differ only in their interaction.
        err = max(
            abs(g.p.sum(-1) - alt.p.sum(-1)).max(),
            abs(g.p.sum(0) - alt.p.sum(0)).max(),
            abs(g.h - alt.h).max(),
        )
        assert err < 1e-10
        r = entry[3]
        assert abs(r["disable"] - r["newcalc"]).max() < 1e-10
        assert a.q.rank(r["disable"]) == a.q.rank(r["newcalc"])
        if j < 2:
            assert abs(r["adjust"] - ans).max() < 1e-10
            assert a.q.rank(r["adjust"]) == a.q.rank(ans)
        measures.append(
            [
                float(v)
                for v in (
                    abs(g.p - alt.p).sum() / 2,
                    abs(ans - r["disable"]).max(),
                    abs(ans - r["adjust"]).max(),
                    abs(r["disable"] - r["adjust"]).max(),
                    err,
                )
            ]
        )
    return {"stats": measures}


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
    cls=State,
    execute=forward,
    paths_fn=lambda: PATHS,
    **kw,
):
    State = cls
    PATHS = paths_fn()

    def factory(*args):
        return make(*args, cls=cls)

    def readers(ar, p, models, full):
        bank = a.model.make_bank(p, ar, models, PATHS, factory)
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
        bank = {
            k: State(p, ar, models["adjust"], models[w], mode, ratio) for k in names
        }
        for j, e in enumerate(entries):
            for arm, g in bank.items():
                if t >= 0 and j == t:
                    if arm in ("erase_once", "erase_future"):
                        g.forced = 0.0
                    if arm == "reverse_once":
                        g.forced = -1.0
                if t >= 0 and j > t and arm in ("erase_future", "erase_after"):
                    g.forced = 0.0
                if t >= 0 and j == t + 1 and arm == "erase_next_once":
                    g.forced = 0.0
                y = g.see(*e[:3])
                if (
                    t < 0
                    or j < t
                    or (j == t and arm in ("erase_next_once", "erase_after"))
                ):
                    assert np.array_equal(y, e[3]["memory"])
                e[3][arm] = y

    def restoration(ar, flips, coef, models, seq):
        clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
        old = [e[4] for e in seq]
        clean_same = a.recover(clean, coef, models, False, seq, PATHS, State)
        assert clean_same == a.recover(clean, coef, models, False, seq, PATHS, State)
        if not any(flips):
            assert old == clean_same
        fixed = a.recover(clean, coef, models, True, seq, PATHS, State)
        assert old == a.recover(ar, coef, models, False, seq, PATHS, State)
        assert fixed == a.recover(clean, coef, models, True, seq, PATHS, State)
        changes = sum(
            a.q.rank(np.frombuffer(u[1])) != a.q.rank(np.frombuffer(v[1]))
            for u, v in zip(old, clean_same, strict=True)
        )
        return changes, sum(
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
            assert (
                abs(entries[t][3][selector] - pred[selector][0][bit][1]).max() < 1e-10
            )
        return entries, control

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
    same, revised = restoration(ar, flips, coef, models, seq)
    error = a.duplicate(p, ar, seq, models, PATHS, execute)
    g = readers(ar, p, models, False)["memory"]
    detail = track(seq, g, models, ar, p, PATHS)
    detail["same_trust"] = same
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
