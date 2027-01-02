"""Select a two-way partition of the four incoming cause-wiring components."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_goldencovekite as recent
import torch
from rtm_repair_memodaydory_goldencovekite import (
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
)

SEEDS = range(340101001, 340101009)
PATHS = recent.PATHS.copy()
PATHS["recent"] = PATHS["memory"]
PATHS.update(
    memory=("adjust", "factor_pick_exact", 0.0),
    no_relation=("adjust", "factor_pick_off", 0.0),
    strength=("adjust", "factor_pick_strength", 0.0),
    transport=("adjust", "factor_pick_transfer", 0.0),
    group_mode=("adjust", "factor_pick_recent", 0.0),
)
train = recent.train
BITS = np.array([[0, *s] for s in product((0, 1), repeat=3)], float)
ORDER = np.array([3, 0, 1, 2, 4, 5, 6, 7])


def best(score):
    return ORDER[(score[..., ORDER] >= score.max(-1, keepdims=True) - 1e-12).argmax(-1)]


def scores(u, y, v):
    # Per block, the only large axis shared across candidates has four entries.
    mass = u.sum(0)
    w = conditional(mass)
    A = conditional(u.transpose(1, 2, 3, 0))
    m = w[..., None, :]
    w0, w1 = m * (1 - BITS), m * BITS
    q0, q1 = w0.sum(-1, keepdims=True), w1.sum(-1, keepdims=True)
    b = np.sqrt(q0 * q1) * (conditional(w1) - conditional(w0))
    gy = y @ y.swapaxes(-2, -1)
    Y = b @ gy[:, None]

    def moments(x):
        X = b @ (x @ x.swapaxes(-1, -2))
        cross = (m * X * Y).sum(-1) - (m * X).sum(-1) * (m * Y).sum(-1)
        strength = (X * b).sum(-1) * (Y * b).sum(-1)
        return 2 * cross - strength, strength

    full, strength = moments(A)
    # Two columns, one per possible next sign. Inner products sum over them.
    projected, energy = moments(A @ v[:, None])
    return np.where(
        mass.sum(-1)[..., None, None] > 0,
        np.stack(
            (full, strength, projected * 0.5, energy * 0.5, (q0 * q1)[..., 0]), -1
        ),
        0.0,
    )


def choose(key, weights, features, mass):
    if key in ("off", "recent"):
        return np.full((2, 2), 3 if key == "recent" else 0)
    return best(features[..., {"exact": 0, "strength": 1, "transfer": 2}[key]])


class State(recent.State):
    policy = staticmethod(choose)

    def __init__(self, p, ar, core, w, mode, ratio):
        super().__init__(p, ar, core, w, mode, ratio)
        self.selecting = self.key.startswith("pick_")
        if self.selecting:
            self.h = np.repeat(self.h[:, None, :, :], 2, axis=1)

    def see(self, row, mask, pack):
        if not self.selecting:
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
        key = self.key.removeprefix("pick_")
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
        f = scores(incoming, y, v)
        index = self.policy(key, self.w, f, mass.sum(-1))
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


def candidates(J, v):
    # Independent dense reference, with one 9 x 10 table per partition.
    raw = J.permute(0, 2, 3, 4, 1, 5)
    block = raw.sum((-3, -2, -1))
    B = raw / block[..., None, None, None].clamp_min(1e-100)
    M, N = B.sum(-1), B.sum(-2)
    S = J.new_tensor(BITS)

    def group(s):
        x, y = s @ M, s @ N
        size = x.sum(-1, keepdim=True)
        return x[..., None] * y[..., None, :] / size[..., None].clamp_min(1e-100), size

    q0, m0 = group(1 - S)
    q1, m1 = group(S)
    Q = q0 + q1
    center = Q[..., :1, :, :]
    R = Q - center
    err = B.sum(-3).unsqueeze(-3) - Q

    def score(d, r):
        loss = d.square().sum((-1, -2))
        return loss[..., :1] - loss, r.square().sum((-1, -2))

    full, sq = score(err, R)
    proj = v.transpose(-1, -2)[:, :, None, None]
    transfer, energy = score(proj @ err, proj @ R)
    features = torch.stack(
        (full, sq, transfer * 0.5, energy * 0.5, (m0 * m1).squeeze(-1)), -1
    )
    return features, block, Q


def ordered(score):
    order = torch.tensor(ORDER)
    return order[
        (score[..., order] >= score.amax(-1, keepdim=True) - 1e-12).long().argmax(-1)
    ]


def decide(key, w, f, mass):
    if key in ("off", "recent"):
        return torch.full(mass.shape, 3 if key == "recent" else 0, dtype=torch.long)
    return ordered(f[..., {"exact": 0, "strength": 1, "transfer": 2}[key]])


def switches(p, scale, lag, history):
    r = scale * p.new_tensor(SIDES)[None, :, None] * p.new_tensor([1.0, -1.0])
    l = lag * torch.cat([history, -history], 1)
    return 0.42 - 0.5 * torch.cat(
        [r.expand(len(p), 3, 2), l[..., None].expand(-1, -1, 2)], 1
    )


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
):
    if not mode.startswith("factor_pick_"):
        return recent.forward(
            data, core, w, mode, ratio, trace, losses, examples, gates, pattern
        )
    key = mode.removeprefix("factor_pick_")
    p, e, _, obs, masks, tabs, _, _, _ = data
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
        moved = 0.9 * joint + 0.05 * (joint[..., GROUP[1]] + joint[..., GROUP[2]])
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
        f, total, Q = candidates(J, v)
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
    choices = []

    def logged(*values, **kwargs):
        return execute(*values, **kwargs, record=choices)

    z = recent.run(*args, **kw, execute=logged)
    assert len(choices) == 20
    z["detail"]["choices"] = choices
    return z


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
