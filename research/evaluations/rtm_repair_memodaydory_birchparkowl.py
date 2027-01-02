"""Learn a wiring-sensitive write from a common set of two-step alternatives."""

import json

import numpy as np
import rtm_repair_memodaydory_mintvaleswift as focused
import rtm_repair_memodaydory_rainforkskua as joint
import torch
from rtm_repair_memodaydory_mintvaleswift import (
    BITS,
    GROUP,
    MASS,
    a,
    answers,
    dense,
    normalize,
    switches,
)
from rtm_repair_memodaydory_rainforkskua import local, shared

SEEDS = range(342501001, 342501009)
PATHS = focused.PATHS.copy()
PATHS["likelihood"] = PATHS["memory"]
PATHS.update(
    memory=("wire_real", "factor_wire_fit_real", 0.0),
    wire_reverse=("wire_reverse", "factor_wire_fit_reverse", 0.0),
    wire_same=("wire_real", "factor_wire_fit_reverse", 0.0),
    wire_default=("wire_real", "factor_wire_fit_plain", 0.0),
    wire_legacy=("wire_legacy", "factor_pick_local_rel", 0.0),
    wire_marker=("wire_marker", "factor_pick_local_mass", 0.0),
)
FIELDS = {"real": [0, 1, 2, 3, 4], "reverse": [0, 1, 5, 6, 8], "plain": [0, 1, 0, 1, 0]}


def choose(key, w, f, mass):
    if not key.startswith("fit_"):
        return focused.choose(key, w, f, mass)
    values = f[..., FIELDS[key[4:]]] * np.square(mass)[..., None, None]
    return local.select(shared.rank(values, "rel", w))


def decide(key, w, f, mass):
    if not key.startswith("fit_"):
        return focused.decide(key, w, f, mass)
    values = f[..., FIELDS[key[4:]]] * mass.square()[..., None, None]
    scores = shared.features(values, "rel") @ w
    order = torch.tensor([3, 0, 1, 2, 4, 5, 6, 7])
    return order[
        ((scores.amax(-1, keepdim=True) - scores[..., order]) <= 1e-7).long().argmax(-1)
    ]


class State(focused.State):
    policy = staticmethod(local.choose)

    def see(self, row, mask, pack):
        if self.key.startswith("wire_fit_"):
            prior = (self.p.sum(0)[..., None] * self.h).sum(2)
            lhs = focused.conditional(prior.sum(1))
            rhs = focused.conditional(
                (prior * focused.like(row, mask).transpose(0, 2, 1)).sum(1)
            )
            self.distance = 0.5 * abs(rhs - lhs).sum(-1)
        return super().see(row, mask, pack)

    def select_wire(self, key, w, f, mass):
        if key.startswith("fit_"):
            temper(f, self.distance)
        self.selected = choose(key, w, f, mass)
        return self.selected


def temper(f, distance):
    amount = np.where(distance > 1e-10, distance, 0.0)[:, None, None]
    for i in (4, 8):
        f[..., i] = amount * f[..., i] + (1 - amount) * f[..., 0]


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
    if mode.startswith("factor_pick_local_"):
        return local.forward(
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
    if not mode.startswith(("factor_wire_fit_", "factor_wire_teacher")):
        return focused.forward(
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
        # Downweight a change in proportion to its total variation.
        current = obs[:, t].transpose(-1, -2)
        gap = (normalize(pr.sum(2)) - normalize((pr * current).sum(2))).abs().sum(
            -1
        ) * 0.5
        amount = torch.where(gap > 1e-10, gap, 0.0)[:, :, None, None]
        for j in (4, 8):
            f[..., j] = f[..., 0] + amount * (f[..., j] - f[..., 0])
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


def teacher(key, w, f, mass):
    return torch.full(mass.shape, 3, dtype=torch.long)


def collect(data, core):
    # Capture inputs on a fixed recent-mode trajectory without using future answers.
    rows = []

    def save(t, f, total, Q):
        if t < 18:
            rows.append(f * total.square()[..., None, None])

    path = forward(
        data, core, None, "factor_wire_teacher", 0.0, policy=teacher, coach=save
    )
    ref = focused.base.forward(data, core, None, "factor_pick_recent", 0.0)
    assert (path - ref).abs().max() < 1e-10
    return torch.stack(rows, 1)


def train(first, coef, n=8):
    models, curves = focused.train(first, coef, n)
    data = a.model.matched(first, coef, n)
    inputs = collect(data, models["adjust"])
    old, cost, error = joint.examples(data, models["adjust"])
    curves["joint_error"] = error
    curves["wire"] = {}
    for key in ("real", "reverse", "legacy", "marker"):
        x = inputs[..., FIELDS[key]] if key in FIELDS else old
        w, curve, err = joint.fit(x, cost, "mass" if key == "marker" else "rel")
        models["wire_" + key] = w
        curves["wire"][key] = [curve, err]
    return models, curves


def run(*args, **kw):
    cls = kw.setdefault("cls", State)
    fn = kw.pop("execute", forward)
    paths = kw.setdefault("paths_fn", lambda: PATHS)()
    tag, mode, ratio = paths["memory"]
    if not mode.startswith("factor_wire_fit_"):
        return focused.run(*args, **kw, execute=fn)
    acquire = kw.pop("acquire", a.observations)
    ref = []

    def collect_obs(*values):
        payload = acquire(*values)
        _, ar, _, p, baseline, checks, details = payload
        stream = list(baseline)
        if details:
            stream[details[0]] = checks["calculator"][1]
        models = values[6]
        g = cls(p, ar, models["adjust"], models[tag], mode, ratio)
        for row, mask, pack in stream:
            pred = g.see(row, mask, pack)
            ref.append((g.p.copy(), g.h.copy(), pred.copy(), g.selected.tolist()))
        return payload

    def check(*values, **kwargs):
        y = fn(*values, **kwargs)
        if "order" not in kwargs:
            for (u, h, pr, index), (r, m, t), choice in zip(
                ref, values[5], kwargs["record"], strict=True
            ):
                assert index == choice, "partition"
                assert abs(u - r).max() < 1e-10, "mass"
                assert abs(h - m).max() < 1e-10, "wiring"
                assert abs(pr - t).max() < 1e-10, "prediction"
                assert a.q.rank(pr) == a.q.rank(t), "rank"
        return y

    return focused.run(*args, **kw, acquire=collect_obs, execute=check)


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
