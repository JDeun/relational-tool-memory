"""Use observable wiring evidence to decide which dependence to retain."""

import json

import numpy as np
import rtm_repair_memodaydory_cherrywindauk as base
import torch
from rtm_repair_memodaydory_cherrywindauk import (
    BITS,
    GROUP,
    MASS,
    SIDES,
    a,
    answers,
    conditional,
    groups,
    intervene,
    keep,
    like,
    normalize,
    read,
    switches,
)

SEEDS = range(342101001, 342101009)
PATHS = base.PATHS.copy()
PATHS["exact"] = PATHS["memory"]
PATHS.update(
    memory=("adjust", "factor_wire_live", 0.0),
    natural=("adjust", "factor_wire_flat", 0.0),
    swapped=("adjust", "factor_wire_swap", 0.0),
    delta=("adjust", "factor_wire_change", 0.0),
    live_direction=("adjust", "factor_wire_project", 0.0),
    natural_direction=("adjust", "factor_wire_std", 0.0),
)
train = base.train
ORDER = np.array([6, 1, 9, 0, 4, 8, 2, 5, 7, 3])
COL = {"flat": 0, "std": 1, "live": 2, "project": 3, "change": 4, "swap": 5}


def move(x):
    return 0.9 * x + 0.05 * (x[..., GROUP[1]] + x[..., GROUP[2]])


def divide(x, y):
    return np.divide(x, y, out=np.zeros_like(x), where=y > 0)


def evidence(pr, L):
    old = pr.sum(1)
    posterior = (pr * L).sum(1)
    return move(divide(posterior, old)), move(
        abs(conditional(posterior) - conditional(old))
    )


def scores(u, y, v, ell, change):
    mass = u.sum(0)
    weight = divide(mass, mass.sum(-1, keepdims=True))
    A = conditional(u.transpose(1, 2, 3, 0))
    z = weight[..., None] * y[:, None]
    p = z.sum(-2)
    # Condition on the wire before forming any errors to avoid 1 / p**2.
    given = divide(z, p[..., None, :])

    def recover(mask):
        group = conditional(mask * weight[..., None, :])
        return group[..., None] * (mask @ given)[..., None, :]

    d = given[..., None, :, :] - recover(BITS) - recover(1 - BITS)

    def improvement(x):
        gram = x @ x.swapaxes(-1, -2)
        dist = (d * (gram[..., None, :, :] @ d)).sum(-2)
        return dist[..., :1, :] - dist

    raw = improvement(A)
    projected = 0.5 * improvement(A @ v[:, None])

    def focus(l):
        h = l[:, None] * p
        denom = h.sum(-1, keepdims=True)
        return np.where(denom > 0, divide(h, denom), p)

    live = focus(ell)
    delta = focus(change)
    rev = focus(ell[:, ::-1])
    avg = lambda err, alpha: (err * alpha[..., None, :]).sum(-1)
    return np.stack(
        [
            avg(raw, p),
            avg(projected, p),
            avg(raw, live),
            avg(projected, live),
            avg(raw, delta),
            avg(raw, rev),
            avg(projected, rev),
            avg(projected, delta),
            avg(raw, focus(change[:, ::-1])),
            avg(projected, focus(change[:, ::-1])),
        ],
        -1,
    )


def choose(key, w, f, mass):
    return base.best(f[..., COL[key]])


class State(base.State):
    select_wire = staticmethod(choose)

    def __init__(self, p, ar, core, w, mode, ratio):
        super().__init__(p, ar, core, w, mode, ratio)
        if self.key.startswith("wire_"):
            self.h = np.repeat(self.h[:, None], 2, axis=1)

    def see(self, row, mask, pack):
        if not self.key.startswith("wire_"):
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
        key = self.key.removeprefix("wire_")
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
        f = scores(incoming, y, v, *evidence(pr, L))
        index = self.select_wire(key, self.w, f, mass.sum(-1))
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


def dense(J, v, prior, L, neighbors, rev):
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
    old = prior.sum(2)
    post = (prior * L).sum(2)

    def align(x):
        return 0.9 * x + 0.05 * (x[..., neighbors[0]] + x[..., neighbors[1]])

    ell = align(post / old.clamp_min(1e-100))
    change = align((normalize(post) - normalize(old)).abs())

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
    if not mode.startswith("factor_wire_"):
        return base.forward(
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
    key = mode.removeprefix("factor_wire_")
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
        f, total, Q = dense(J, v, pr, obs[:, t].transpose(-1, -2), neighbors, rev)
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
    kw.setdefault("cls", State)
    execute = kw.pop("execute", forward)
    kw.setdefault("paths_fn", lambda: PATHS)
    gaps = []

    def verified(*values, **kwargs):
        y = execute(*values, **kwargs)
        other = []
        trace = []
        alternate = execute(*values[:5], trace, order=ORDER, record=other)
        assert other == kwargs["record"]
        for (p, h, ans), (x, u, z) in zip(values[5], trace, strict=True):
            assert a.q.rank(ans) == a.q.rank(z)
            gaps.append(
                float(
                    max(
                        abs(p - x).max(),
                        abs(h[..., ORDER] - u).max(),
                        abs(ans - z).max(),
                    )
                )
            )
        assert (
            len(gaps) == 20
            and max(gaps) < 1e-10
            and (y - alternate).abs().max() < 1e-10
        )
        return y

    z = base.run(*args, **kw, execute=verified)
    z["detail"]["rename"] = max(gaps)
    return z


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
