"""Keep different lag evidence per interpretation, without separate partition posteriors."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_freshcoastwren import (
    GROUP,
    Joint,
    Memory,
    a,
    answers,
    classify,
    d,
    damage,
    h,
    initial,
    joint_loss,
    loss_at,
    m,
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

SEEDS = range(305301001, 305301009)


def compressed_loss(data, w):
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
        top = post.sum(1, keepdim=True)
        w = post.sum((3, 4), keepdim=True) / top.sum((3, 4), keepdim=True)
        z = ((1 - fade) * w + fade / 6) * top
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
    for key in ("memory", "joint", "shared"):
        z = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            loss = (
                compressed_loss(data, z)
                if key == "memory"
                else (joint_loss(data, z) if key == "joint" else loss_at(data, z, key))
            )
            curves[key].append(loss.item())
            loss.backward()
            opt.step()
        models[key] = z.detach().numpy().copy()
    return models, curves


class Conditional:
    def __init__(self, p, ar, w, tag):
        self.pre = p
        self.w = np.full((6, 2), 1 / 6)
        self.scale, self.fade = rates(w)
        self.tag = tag
        self.last = [2 * int(r[2]) - 1 for r in ar[-2:]]
        self.r = np.ones(6)

    def prior(self, base=False):
        rho = self.r @ self.w
        if len(self.last) == 3:
            if self.tag == "negative":
                rho = 0.32 - rho
            if base and self.tag == "readout":
                rho = np.full(2, 0.16)
        flip = ((1 - rho) / 2)[:, None, None]
        return self.pre * (1 - flip) + self.pre[..., ::-1] * flip

    def see(self, row, mask, pack):
        obs = d.like(row, mask)
        mass = self.prior(True) * obs
        post = mass / mass.sum()
        view = self.prior() * obs if self.tag == "readout" else mass
        y = read(view / view.sum(), mask, pack)
        same = (self.pre * obs).sum((1, 2))
        rev = (self.pre[..., ::-1] * obs).sum((1, 2))
        like = same + rev + self.r[:, None] * (same - rev)
        u = self.w * like
        self.w = (1 - self.fade) * u / u.sum(0) + self.fade / 6
        self.pre = 0.9 * post + 0.05 * (post[:, GROUP[1]] + post[:, GROUP[2]])
        self.last = self.last[-2:] + [2 * int(row[6]) - 1]
        g = np.array(self.last[::-1])
        self.r = 0.16 + self.scale * np.r_[g, -g]
        return y

    def snap(self, y):
        return (
            self.pre.tobytes(),
            y.tobytes(),
            self.w.tobytes(),
            tuple(self.last),
            self.r.tobytes(),
        )


class Reference:
    def __init__(self, p, ar, w):
        self.p = np.stack([p / 6] * 6)
        self.scale, self.fade = rates(w)
        self.history = [int(u[2]) * 2 - 1 for u in ar]

    def see(self, row, mask, pack):
        raw = self.p * d.like(row, mask)[None]
        mass = raw / raw.sum()
        top = mass.sum(0)
        y = read(top, mask, pack)
        u = mass.sum((2, 3))
        self.w = (1 - self.fade) * u / u.sum(0) + self.fade / 6
        v = self.w[:, :, None, None] * top[None]
        z = 0.9 * v + 0.05 * (v[:, :, GROUP[1]] + v[:, :, GROUP[2]])
        self.history.append(int(row[6]) * 2 - 1)
        f = np.array(
            [
                0.42 - 0.5 * self.scale * sg * self.history[-1 - k]
                for sg in (1, -1)
                for k in range(3)
            ]
        )[:, None, None, None]
        self.p = (1 - f) * z + f * z[..., ::-1]
        return y


def replay(ar, coef, models, certain, entries):
    b = Conditional(initial(ar, coef, certain), ar, models["memory"], "memory")
    return [b.snap(b.see(*e[:3])) for e in entries]


def run(seed, k, kind, interrupt, coef, flips, models):
    events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
    ar, logs = transfer(events, k % 2, flips)
    start = initial(ar, coef)
    bank = {
        t: Conditional(start, ar, models["memory"], t)
        for t in ("memory", "negative", "readout")
    }
    bank["erase"] = Memory(start, ar, models, "memory")
    bank["fixed"] = Memory(start, ar, models, "fixed")
    bank["shared"] = Memory(start, ar, models, "shared")
    bank["joint"] = Joint(start, ar, models["joint"], "memory")
    ref = Reference(start, ar, models["memory"])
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
        y = pred["memory"]
        error = max(
            error,
            float(abs(direct - y).max()),
            float(abs(b.prior() - ref.p.sum(0)).max()),
            float(abs(b.w - ref.w).max()),
        )
        assert q.rank(y) == q.rank(direct) and error < 1e-10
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
        conditional=True,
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
