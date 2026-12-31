"""Keep a separate measure of which wires a single real recheck distinguished."""

import json

import numpy as np
import rtm_repair_memodaydory_birchparkowl as previous
import rtm_repair_memodaydory_mintvaleswift as wire
import torch
from rtm_repair_memodaydory_mintvaleswift import (
    BITS,
    GROUP,
    MASS,
    SIDES,
    a,
    answers,
    base,
    conditional,
    groups,
    intervene,
    keep,
    like,
    normalize,
    read,
    switches,
)

SEEDS = range(342701001, 342701009)
PATHS = previous.PATHS.copy()
PATHS["aligned"] = PATHS["memory"]
PATHS.update(
    memory=("adjust", "factor_wire_history_retain", 0.0),
    hist_swap=("adjust", "factor_wire_history_invert", 0.0),
    hist_once=("adjust", "factor_wire_history_once", 0.0),
    hist_flat=("adjust", "factor_wire_history_flat", 0.0),
    hist_project=("adjust", "factor_wire_history_project", 0.0),
)
train = previous.train
COL = {"retain": 2, "invert": 5, "once": 4, "flat": 0, "project": 3}


class Checked(tuple):
    """Attach only the original likelihood for the very same observed requests."""


def attach(baseline, checked, t):
    row, mask, pack = checked
    original, prior_mask, _ = baseline[t]
    assert np.array_equal(mask, prior_mask)
    augmented = Checked(pack)
    augmented.before = like(original, prior_mask).transpose(0, 2, 1)
    assert (like(row, mask).transpose(0, 2, 1) <= augmented.before + 1e-12).all()
    return row, mask, augmented


def choose(key, w, f, mass):
    return base.best(f[..., COL[key]])


class State(previous.State):
    use_history = staticmethod(choose)

    def __init__(self, p, ar, core, w, mode, ratio):
        super().__init__(p, ar, core, w, mode, ratio)
        if self.key.startswith("wire_history_"):
            self.profile = np.zeros((2, 10))

    def see(self, row, mask, pack):
        if not self.key.startswith("wire_history_"):
            return super().see(row, mask, pack)
        old = self.p.sum((1, 2, 3))
        L = like(row, mask).transpose(0, 2, 1)
        w = self.h * L[:, :, None, :]
        mass = self.p * w.sum(-1)
        self.evidence = mass.sum()
        assert self.evidence > 0
        posterior = mass / self.evidence
        x = posterior.sum(-1)
        q = (self.p.sum(0)[..., None] * w).sum(2) / self.evidence
        now = x.sum((1, 2))
        self.belief = groups(now)
        ans = read(q.transpose(0, 2, 1), mask, pack)
        key = self.key.removeprefix("wire_history_")
        self.gain = float((key != "off") if self.forced is None else self.forced)
        self.forced = None
        fade = self.fade * keep("adjust", self.core, old, now, self.evidence)
        components = (1 - fade) * posterior + fade * MASS[
            :, None, None, None
        ] * posterior.sum(0)
        y = conditional(w)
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

        incoming = (t[..., None] * components[:, :, None, :, :]).reshape(9, 2, 2, 4)
        y = y.reshape(2, 4, 10)
        mass = incoming.sum(0)
        v = np.repeat(flip.T[..., None], 2, axis=-1)
        for i, sign in [(3, 1), (6, -1)]:
            v[:, i, :] = 0.42 - 0.5 * self.lag * sign * np.array([1.0, -1.0])
            v[:, i + 1 : i + 3, :] = flip[i : i + 2].T[..., None]
        pr = (self.p.sum(0)[..., None] * self.h).sum(2)
        plain = getattr(pack, "before", L)
        diff = abs(conditional((pr * L).sum(1)) - conditional((pr * plain).sum(1)))
        fresh = wire.move(np.where(diff.sum(-1, keepdims=True) > 1e-10, diff, 0.0))
        self.profile = wire.move(self.profile) + fresh
        f = wire.scores(incoming, y, v, self.profile, fresh)
        index = self.use_history(key, self.w, f, mass.sum(-1))
        bit = BITS[index]
        S = np.stack((1 - bit, bit), -1)
        u = np.einsum("ircj,rcjk->irck", incoming, S)
        self.h = conditional(np.einsum("rcj,rcjk,rjg->rckg", mass, S, y))
        self.p = intervene(u, self.gain)
        assert self.p.size + self.h.size == 152 and self.p.min() >= 0
        assert abs(self.p.sum() - 1) < 1e-10 and abs(ans.sum() - 1) < 1e-10
        assert abs(self.p.sum(-1) - incoming.sum(-1)).max() < 1e-10
        assert abs((self.p.sum(0)[..., None] * self.h).sum(2) - mass @ y).max() < 1e-10
        return ans


def dense(J, v, profile, fresh, rev):
    _, total, Q = base.candidates(J, v)
    # Reconstruct the error for every cause, partition and wire independently.
    full = J.sum(-2).permute(0, 2, 3, 1, 4) / total[..., None, None].clamp_min(1e-100)
    p = full.sum(-2)
    err = (full.unsqueeze(-3) - Q) / p[..., None, None, :].clamp_min(1e-100)

    def gain(e):
        loss = e.square().sum(-2)
        return loss[..., :1, :] - loss

    raw = gain(err)
    directed = 0.5 * gain(v.transpose(-1, -2)[:, :, None, None] @ err)
    ell, change = profile, fresh

    def focus(vec):
        h = p * vec[:, :, None]
        s = h.sum(-1, keepdim=True)
        return torch.where(s > 0, h / s.clamp_min(1e-100), p)

    weights = torch.stack(
        (p, focus(ell), focus(change), focus(ell[..., rev]), focus(change[..., rev])),
        -1,
    )
    u = raw @ weights
    z = directed @ weights
    f = torch.stack(
        (
            u[..., 0],
            z[..., 0],
            u[..., 1],
            z[..., 1],
            u[..., 2],
            u[..., 3],
            z[..., 3],
            z[..., 2],
            u[..., 4],
            z[..., 4],
        ),
        -1,
    )
    return f, total, Q


def decide(key, w, f, mass):
    return base.ordered(f[..., COL[key]])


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
    policy=decide,
    record=None,
    coach=None,
    order=None,
):
    if not mode.startswith("factor_wire_history_"):
        return previous.forward(
            data,
            core,
            w,
            mode,
            ratio,
            trace,
            losses,
            examples,
            gates,
            pattern,
            record=record,
        )
    key = mode.removeprefix("factor_wire_history_")
    p, e, _, obs, masks, tabs, _, _, _ = data
    if order is None:
        order = np.arange(10)
    inverse = np.argsort(order)
    neighbors = [inverse[np.asarray(GROUP[j])[order]] for j in (1, 2)]
    rev = inverse[9 - order]
    p = p[:, :, order]
    obs = obs[:, :, :, order]
    masks = masks[..., order]
    tabs = tabs.unflatten(-2, (10, 2))[:, :, order].flatten(2, 3)
    probs = p.new_tensor(MASS)
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    P = (p.sum(2)[:, None] * probs[None, :, None, None])[..., None] * torch.eye(
        2, dtype=p.dtype
    )
    H = normalize(p.transpose(-1, -2))[:, :, None].expand(-1, -1, 2, -1, -1)
    baseline = data[7][:, :, :, order]
    profile = torch.zeros_like(p[..., 0])

    def move(x):
        return 0.9 * x + 0.05 * (x[..., neighbors[0]] + x[..., neighbors[1]])

    out = []
    for t in range(20):
        before = P.sum((2, 3, 4))
        D = (
            P[..., None]
            * H[:, None]
            * obs[:, t].transpose(-1, -2)[:, None, :, :, None, :]
        )
        z = D.sum((1, 2, 3, 4, 5))
        post = D / z[:, None, None, None, None, None]
        q = post.sum((1, 4)).transpose(-1, -2)
        ans = answers(q, masks[:, t], tabs[:, t])
        out.append(ans)
        now = post.sum((2, 3, 4, 5))
        info = torch.stack(
            (
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - before).abs().sum(1),
            ),
            1,
        )
        forget = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
            :, None, None, None, None, None
        ]
        joint = (1 - forget) * post + forget * probs[
            None, :, None, None, None, None
        ] * post.sum(1, keepdim=True)
        moved = 0.9 * joint + 0.05 * (
            joint[..., neighbors[0]] + joint[..., neighbors[1]]
        )
        history = e[:, t + 2 : t + 5, 40].flip(-1)
        flip = switches(p, scale, lag, history)
        T = torch.where(
            torch.eye(2, dtype=torch.bool),
            1 - flip[..., None, None],
            flip[..., None, None],
        )
        J = (T[..., None, None] * moved[:, :, :, None]).flatten(4, 5)
        v = torch.stack(
            [
                switches(
                    p,
                    scale,
                    lag,
                    torch.cat([torch.full_like(history[:, :1], b), history[:, :2]], 1),
                ).transpose(-1, -2)
                for b in (1.0, -1.0)
            ],
            -1,
        )
        pr = (P.sum(1)[..., None] * H).sum(-2)
        simple = (pr * baseline[:, t].transpose(-1, -2)).sum(2)
        real = (pr * obs[:, t].transpose(-1, -2)).sum(2)
        d = (normalize(real) - normalize(simple)).abs()
        fresh = move(torch.where(d.sum(-1, keepdim=True) > 1e-10, d, 0.0))
        profile = move(profile) + fresh
        f, total, Q = dense(J, v, profile, fresh, rev)
        index = policy(key, w, f, total)
        if coach is not None:
            coach(t, f, total, Q)
        if record is not None:
            record.append(index[0].tolist())
        bit = p.new_tensor(BITS)[index]
        S = torch.stack((1 - bit, bit), -1)
        V = torch.einsum("bircjg,brcjk->birckg", J, S)
        P = V.sum(-1)
        H = normalize(V.sum(1))
        if trace is not None:
            trace.append((P[0].numpy(), H[0].numpy(), ans[0].numpy()))
    return torch.stack(out, 1)


def run(*args, **kw):
    cls = kw.setdefault("cls", State)
    execute = kw.pop("execute", forward)
    paths = kw.setdefault("paths_fn", lambda: PATHS)()
    acquire = kw.pop("acquire", a.observations)
    visible = {}

    def observe(*values):
        pattern, ar, logs, p, stream, checks, details = acquire(*values)
        seq = list(stream)
        if details:
            t = details[0]
            checks = {
                key: (bit, attach(stream, record, t))
                for key, (bit, record) in checks.items()
            }
            seq[t] = checks["calculator"][1]
        # All likelihoods here are from the original public requests, before
        # verification. The tensor reader consults only baseline[:,t] at step t.
        visible["base"] = torch.from_numpy(
            np.stack([like(row, mask) for row, mask, _ in stream])[None]
        )
        visible["stream"] = seq
        visible["ar"] = ar
        return pattern, ar, logs, p, stream, checks, details

    def include(data):
        return (*data[:7], visible["base"], data[-1])

    def duplicate(data, *values, **kwargs):
        return execute(include(data), *values, **kwargs)

    z = previous.run(*args, **kw, acquire=observe, execute=duplicate)
    data, pred, tags = z["_pending"]
    z["_pending"] = (include(data), pred, tags)
    ar = visible["ar"]
    coef, flips, models = args[4:7]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    tag, mode, ratio = paths["memory"]

    def replay(archive, certain):
        p = a.initial(archive, coef, certain)
        g = cls(p, archive, models["adjust"], models[tag], mode, ratio)
        res = []
        for row, mask, pack in visible["stream"]:
            y = g.see(row, mask, pack)
            res.append((a.snapshot(g, y, g.h), g.profile.tobytes()))
        return res

    old = replay(ar, False)
    repaired = replay(clean, True)
    assert old == replay(ar, False) and repaired == replay(clean, True)
    pivot = z["pivot"]
    profile = [float(np.frombuffer(u[1]).sum()) for u in old]
    assert all(x == 0 for j, x in enumerate(profile) if j < pivot or pivot < 0)
    if pivot >= 0:
        assert np.ptp(profile[pivot:]) < 1e-10
    z["detail"]["recheck_strength"] = profile[-1]
    z["detail"]["recheck_revised"] = sum(
        x[1] != y[1] for x, y in zip(old, repaired, strict=True)
    )
    if mode == "factor_wire_history_retain":
        assert z["before"]["scores"]["hist_flat"][4] == 0
        if pivot >= 0:
            assert z["at"]["scores"]["hist_flat"][4] == 0
            assert z["at"]["scores"]["hist_once"][4] == 0
    return z


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
