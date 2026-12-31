"""Retain dependence between lag hypotheses and the entire relation posterior."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_blueheathfinch import visible
from rtm_repair_memodaydory_orchardrockkite import (
    GROUP,
    Memory,
    a,
    answers,
    classify,
    d,
    damage,
    h,
    initial,
    loss_at,
    m,
    moments,
    prepare,
    q,
    rates,
    read,
    samples,
    score,
    transfer,
    variant,
    votes,
    x,
)

SEEDS = range(305101001, 305101009)


def joint_loss(data, w):
    p, e, _, obs, masks, tabs, _, _, target = data
    state = p[:, None].expand(-1, 6, -1, -1, -1) / 6
    scale = 0.8 * w[0].sigmoid()
    fade = 0.5 * w[1].sigmoid()
    errors = []
    for t in range(20):
        mass = state * obs[:, t, None]
        post = mass / mass.sum((1, 2, 3, 4), keepdim=True)
        y = answers(post.sum(1), masks[:, t], tabs[:, t])
        errors.append((y - target[:, t]).square().sum(1).mean())
        z = (1 - fade) * post + fade * post.sum(1, keepdim=True) / 6
        z = 0.9 * z + 0.05 * (z[:, :, :, GROUP[1]] + z[:, :, :, GROUP[2]])
        signs = e[:, t + 2 : t + 5, 40].flip(-1)
        rho = 0.16 + scale * torch.cat((signs, -signs), 1)[:, :, None, None, None]
        state = ((1 + rho) * z + (1 - rho) * z.flip(-1)) / 2
    return torch.stack(errors).mean()


@torch.enable_grad()
def train(first, coef, n=8):
    data = samples(first, coef, n)
    models = {}
    curves = {}
    for key in ("memory", "local", "shared"):
        z = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            loss = joint_loss(data, z) if key == "memory" else loss_at(data, z, key)
            curves[key].append(loss.item())
            loss.backward()
            opt.step()
        models[key] = z.detach().numpy().copy()
    return models, curves


class Joint:
    def __init__(self, p, ar, w, tag):
        self.v = np.repeat(moments(p)[None], 6, axis=0) / 6
        self.scale, self.fade = rates(w)
        if tag == "negative":
            self.scale *= -1
        self.last = [int(u[2]) * 2 - 1 for u in ar[-2:]]
        self.erase = tag == "erase"

    def see(self, row, mask, pack):
        a, b, d, c = self.v.transpose(1, 0, 2)
        e, f = row[3].T
        s, t = (e + f) / 2, (e - f) / 2
        mass = s * a + t * np.where(mask, d, b)
        u = (
            np.stack(
                [
                    mass,
                    s * b + t * np.where(mask, c, a),
                    s * d + t * np.where(mask, a, c),
                    s * c + t * np.where(mask, b, d),
                ],
                1,
            )
            / mass.sum()
        )
        top = u.sum(0)
        y = visible(top, mask).ravel() @ pack[2]
        if self.erase:
            u = u[:, 0].sum(1)[:, None, None] * top
        z = (1 - self.fade) * u + self.fade * top / 6
        self.v = 0.9 * z + 0.05 * (z[:, :, GROUP[1]] + z[:, :, GROUP[2]])
        self.last = self.last[-2:] + [2 * int(row[6]) - 1]
        g = np.array(self.last[::-1])
        self.v[:, 1:3] *= (0.16 + self.scale * np.r_[g, -g])[:, None, None]
        return y

    def snap(self, y):
        return (self.v.tobytes(), y.tobytes(), tuple(self.last))


class Full:
    def __init__(self, p, ar, w):
        self.p = np.stack([p / 6] * 6)
        self.scale, self.fade = rates(w)
        self.signs = [int(r[2]) * 2 - 1 for r in ar]

    def see(self, row, mask, pack):
        mass = self.p * d.like(row, mask)[None]
        z = mass / mass.sum()
        y = read(z.sum(0), mask, pack)
        step = np.eye(6) * (1 - self.fade) + self.fade / 6
        u = np.einsum("ij,jhgm->ihgm", step, z)
        v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
        self.signs.append(int(row[6]) * 2 - 1)
        r = np.array(
            [
                0.42 - 0.5 * self.scale * sg * self.signs[-1 - k]
                for sg in (1, -1)
                for k in range(3)
            ]
        )[:, None, None, None]
        self.p = (1 - r) * v + r * v[..., ::-1]
        return y


def replay(ar, coef, models, certain, entries):
    b = Joint(initial(ar, coef, certain), ar, models["memory"], "memory")
    return [b.snap(b.see(*e[:3])) for e in entries]


def run(seed, k, kind, interrupt, coef, flips, models):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    start = initial(ar, coef)
    bank = {
        t: Joint(start, ar, models["memory"], t)
        for t in ("memory", "erase", "negative")
    }
    params = {**models, "memory": models["shared"]}
    bank.update(
        {
            t: Memory(start, ar, params, t)
            for t in ("shared", "local", "fixed", "readout")
        }
    )
    ref = Full(start, ar, models["memory"])
    collapsed = Memory(start, ar, models, "memory")
    b = bank["memory"]
    entries = []
    error = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        p, _ = votes(bank["fixed"].prior(), masks, pre)
        i = q.rank(p.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        direct = ref.see(row, mask, pack)
        alt = collapsed.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(direct - y).max()),
            float(abs(b.v - np.stack([moments(p) for p in ref.p])).max()),
            float(abs(pred["erase"] - alt).max()),
        )
        assert (
            q.rank(y) == q.rank(direct)
            and q.rank(alt) == q.rank(pred["erase"])
            and error < 1e-10
        )
        pred["direct"] = direct
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _ = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries)
    assert before == replay(ar, coef, models, False, entries) and good == replay(
        clean, coef, models, True, entries
    )
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        lagged=True,
        joint=True,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                models,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
