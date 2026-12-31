"""Share a ten-coordinate relation memory across causes, preserving their masses."""

import json
from copy import deepcopy

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as a
import rtm_repair_memodaydory_glaciercreekwren as prior
import rtm_repair_memodaydory_pearlriverfinch as wide
import torch
from rtm_repair_memodaydory_eveningcoastlark import answers, groups, keep, read
from rtm_repair_memodaydory_frosthavenhawk import certify
from rtm_repair_memodaydory_olivecliffskua import sparse
from rtm_repair_memodaydory_riverfirtern import GROUP, MASS, SIDES
from rtm_repair_memodaydory_starlingwoodlark import like

SEEDS = range(336501001, 336501009)
FLOOR = prior.FLOOR
PATHS = {
    k: (t.replace("inside_", "shared_"), mode, ratio)
    for k, (t, mode, ratio) in wide.PATHS.items()
}
for key, tag in (
    ("wide", "memory"),
    ("wide_proxy", "newcalc"),
    ("wide_local", "local"),
):
    t, mode, ratio = wide.PATHS[tag]
    PATHS[key] = (t, "wide_" + mode, ratio)
PATHS.update(
    blend_ctrl=("shared_mix", "mix", 0.0), same_blend=("shared_gated", "mix", 0.0)
)


def shift(h):
    return 0.9 * h + 0.05 * (h[..., GROUP[1]] + h[..., GROUP[2]])


def direction_of(state, post):
    now = post.sum((1, 2, 3))
    u = post.sum((1, 3)) / np.maximum(now[:, None], 1e-100)
    v = state.sum((0, 1, 3))[None, :]
    change = post.sum((0, 1, 3))[None, :] - v
    return u, v, change / (FLOOR + abs(change).sum(-1, keepdims=True))


class State(wide.State):
    def __init__(self, p, ar, core, w, mode, ratio):
        self.shared = len(w) == 5 and not mode.startswith(("across_", "wide_"))
        super().__init__(p, ar, core, w, mode.removeprefix("wide_"), ratio)
        if self.shared:
            self.h = np.zeros((1, 10))

    def see(self, row, mask, pack):
        if not self.shared:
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
        target, before, direction = direction_of(self.p, post)
        decay = 1 / (1 + np.exp(-w[4]))
        key = self.option
        v = self.h
        if key in ("proxy", "mix"):
            delta = before - 0.1
            v = decay * delta / (FLOOR + abs(delta).sum(-1, keepdims=True))
            if key == "mix":
                v = v + (1 - decay) * direction
        if key == "local":
            v = decay * direction
        if key == "reflect":
            v = -v
        if key == "stateless":
            v = np.zeros_like(v)
        self.signal = float((v * direction).sum())
        info = np.array([1.0, 2 * self.evidence - 1, now @ now, size])
        self.gain = float(sparse(info @ w[:4] + info[1] - 0.5))
        self.ratio = 0.0
        score = 4 * self.gain * v
        tilt = np.exp(score)
        factor = tilt / (1 + (target * (tilt - 1)).sum(-1, keepdims=True))
        weighted = post * factor[:, None, :, None]
        assert abs(weighted.sum((1, 2, 3)) - now).max() < 1e-10
        y = read(weighted.sum(0), mask, pack)
        self.h = shift(decay * self.h + (1 - decay) * direction)
        if key in ("stateless", "local", "proxy", "mix") or (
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
    if mode.startswith(("across_", "wide_")) or len(w) != 5:
        return wide.forward(
            data,
            core,
            w,
            mode.removeprefix("wide_"),
            ratio,
            trace,
            losses,
            examples,
            gates,
            pattern,
        )
    assert ratio == 0.0
    p, e, _, obs, masks, tabs, _, _, _ = data
    mass_prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * mass_prior
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    result = []
    h = p.new_zeros((len(p), 1, 10))
    decay = w[4].sigmoid()
    for t in range(20):
        mass = state * obs[:, t, None]
        z = mass.sum((1, 2, 3, 4))
        post = mass / z[:, None, None, None, None]
        now = post.sum((2, 3, 4))
        prev = state.sum((2, 3, 4))
        d = now - prev
        target = post.sum((2, 4)) / now.clamp_min(1e-100)[..., None]
        before = state.sum((1, 2, 4))[:, None, :]
        change = post.sum((1, 2, 4))[:, None, :] - before
        direction = change / (FLOOR + change.abs().sum(-1, keepdim=True))
        v = h
        if mode in ("proxy", "mix"):
            delta = before - 0.1
            v = decay * delta / (FLOOR + delta.abs().sum(-1, keepdim=True))
            if mode == "mix":
                v = v + (1 - decay) * direction
        if mode == "local":
            v = decay * direction
        if mode == "reflect":
            v = -v
        if mode == "stateless":
            v = torch.zeros_like(v)
        info = torch.stack(
            [torch.ones_like(z), 2 * z - 1, now.square().sum(1), d.abs().sum(1)], 1
        )
        control = info @ w[:4] + info[:, 1] - 0.5
        gain = control.sign() * (control.abs() - 0.20).clamp_min(0.0).tanh()
        if pattern is not None:
            plan = pattern[:, t]
            gain = torch.where(plan == 2.0, gain, plan)
        if gates is not None:
            gates.append(gain)
        tilt = (4 * gain[:, None, None] * v).exp()
        if losses is not None:
            losses.append(-z.log().mean())
        factor = tilt / (1 + (target * (tilt - 1)).sum(-1, keepdim=True))
        q = (post * factor[:, :, None, :, None]).sum(1)
        ans = answers(q, masks[:, t], tabs[:, t])
        result.append(ans)
        h = shift(decay * h + (1 - decay) * direction)
        if mode in ("stateless", "proxy", "local", "mix"):
            h = torch.zeros_like(h)
        if mode == "reset":
            h = h * (gain != 0)[:, None, None]
        forget = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
            :, None, None, None, None
        ]
        carried = post
        u = (1 - forget) * carried + forget * carried.sum(1, keepdim=True) * mass_prior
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
    models, curves = wide.train(first, coef, n)
    data = a.model.matched(first, coef, n)
    curves["shared"] = {}
    for tag, mode in (
        ("gated", "scalar"),
        ("newcalc", "proxy"),
        ("baseonly", "stateless"),
        ("local", "local"),
        ("mix", "mix"),
    ):
        w, curve, err = prior.fit(data, models["adjust"], mode, forward)
        models["shared_" + tag] = w
        curves["shared"][tag] = [curve, err]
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
    decay = 1 / (1 + np.exp(-models["shared_gated"][4]))
    outside = deepcopy(g)
    bank = np.zeros_like(g.h)
    diagnostics = []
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
        assert abs(g.h).sum(-1).max() <= 1.0 + 1e-10
        outside.h = bank.copy()
        joint = outside.p * like(obs[0], obs[1])[None]
        post = joint / joint.sum()
        now = post.sum((1, 2, 3))
        old = outside.p.sum((1, 2, 3))
        d = (post - outside.p).sum((0, 1, 3))[None, :]
        direction = d / (FLOOR + abs(d).sum(-1, keepdims=True))
        # Replay the same evidence outside the reader. Keep the cause masses fixed.
        u = outside.see(*obs)
        tilt = np.exp(4 * g.gain * bank)
        q = post * tilt[:, None, :, None]
        q *= (now / np.maximum(1e-100, q.sum((1, 2, 3))))[:, None, None, None]
        _, _, p, C = a.encode(post, old, joint.sum(), obs[2][2], obs[1])
        _, _, ph, Ch = a.encode(q, old, joint.sum(), obs[2][2], obs[1])
        assert abs(p - ph).max() < 1e-10 and abs(ph @ Ch - answer).max() < 1e-10
        base = a.q.rank(y0)
        idx = a.q.rank(answer)
        separated = certify(p, C, idx, None, False)[0] if base != idx else 0
        diagnostics.append([float(abs(C - Ch).max()), int(base != idx), int(separated)])
        z = decay * bank + (1 - decay) * direction
        bank = 0.9 * z + 0.05 * (z[:, GROUP[1]] + z[:, GROUP[2]])
        err = max(
            abs(answer - u).max(),
            abs(bank - g.h).max(),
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
    return {"trace": sequence, "internal": diagnostics}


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
    for entry, record in zip(seq, detail["internal"], strict=True):
        row = entry[0]
        gold = list(row[4]).index(row[1].checked)
        record.extend(
            [int(a.q.rank(entry[3][key]) == gold) for key in ("memory", "adjust")]
        )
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
