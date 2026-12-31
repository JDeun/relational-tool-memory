"""Train a hard choice on disagreements only and stratify by ex ante margin."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_eveningcoastlark import Exact, keep, reduce_moments
from rtm_repair_memodaydory_pinecoveauk import EPS
from rtm_repair_memodaydory_willowcoastrobin import (
    GROUP,
    MASS,
    SIDES,
    a,
    answers,
    classify,
    d,
    damage,
    evaluate,
    groups,
    initial,
    m,
    moments,
    params,
    prepare,
    q,
    release,
    samples,
    schedule,
    score,
    transfer,
    transition,
    variant,
    visible,
    votes,
    x,
)

SEEDS = range(311101001, 311101009)


from rtm_repair_memodaydory_goldcliffchat import Blend, mixture_loss
from rtm_repair_memodaydory_stillwoodfinch import Exact as Coupled
from rtm_repair_memodaydory_stillwoodfinch import mixture_loss as tied


def hard_loss(data, w):
    bce = []
    counts = []
    p, e, _, obs, masks, tabs, _, _, target = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    strength, lag, fade = w[:3].sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    flat = state
    errors = []
    for t in range(20):
        mass = state * obs[:, t, None]
        post = mass / mass.sum((1, 2, 3, 4), keepdim=True)
        y = answers(post.sum(1), masks[:, t], tabs[:, t])

        norm = mass.sum((1, 2, 3, 4))
        now = post.sum((2, 3, 4))
        old = state.sum((2, 3, 4))
        f = torch.stack(
            [
                torch.ones_like(norm),
                2 * norm - 1,
                now.square().sum(1),
                (now - old).abs().sum(1),
            ],
            1,
        )
        alt = flat * obs[:, t, None]
        alt = alt / alt.sum((1, 2, 3, 4), keepdim=True)
        other = answers(alt.sum(1), masks[:, t], tabs[:, t])

        def correct(v, t=t):
            top = (
                (v.detach() >= v.detach().amax(1, keepdim=True) - EPS).long().argmax(1)
            )
            return top == target[:, t].argmax(1)

        hit = correct(y)
        eligible = hit != correct(other)
        logit = f.detach() @ w[3:]
        bce.append(
            (
                torch.nn.functional.binary_cross_entropy_with_logits(
                    logit, hit.double(), reduction="none"
                )
                * eligible
            ).sum()
        )
        counts.append(int(eligible.sum()))
        errors.append(
            sum((v - target[:, t]).square().sum(1).mean() for v in (other, y)) / 2
        )
        left = alt.sum(-1, keepdim=True)
        total = left.sum(1, keepdim=True)
        center = (
            left
            * alt.sum(1, keepdim=True)
            / torch.where(total > 0, total, torch.ones_like(total))
        )
        u = (1 - fade) * center + fade * center.sum(1, keepdim=True) * prior
        v = 0.9 * u + 0.05 * (u[:, :, :, GROUP[1]] + u[:, :, :, GROUP[2]])
        z = (1 - fade) * post + fade * post.sum(1, keepdim=True) * prior
        z = 0.9 * z + 0.05 * (z[:, :, :, GROUP[1]] + z[:, :, :, GROUP[2]])
        signs = e[:, t + 2 : t + 5, 40].flip(-1)
        direct = (
            strength * p.new_tensor(SIDES)[None, :, None] * p.new_tensor([1.0, -1.0])
        )
        delayed = lag * torch.cat((signs, -signs), 1)
        rho = (
            0.16
            + torch.cat(
                (direct.expand(len(p), 3, 2), delayed[:, :, None].expand(-1, -1, 2)), 1
            )[:, :, :, None, None]
        )
        flat = ((1 + rho) * v + (1 - rho) * v.flip(-1)) / 2
        state = ((1 + rho) * z + (1 - rho) * z.flip(-1)) / 2

    return torch.stack(errors).mean() + torch.stack(bce).sum() / max(
        sum(counts), 1
    ), sum(counts)


@torch.enable_grad()
def train(first, coef, n=8, assign=schedule):
    data = samples(first, coef, n, assign)
    models = {}
    curves = {"eligible": []}
    for key, count in (
        ("memory", 7),
        ("external", 7),
        ("adjust", 7),
        ("coupled", 7),
    ):
        z = torch.zeros(count, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            if key == "memory":
                loss, ncase = hard_loss(data, z)
                curves["eligible"].append(ncase)
            elif key == "coupled":
                loss = tied(data, z, "memory")
            else:
                loss = mixture_loss(data, z, key)
            curves[key].append(loss.item())
            loss.backward()
            opt.step()
        models[key] = z.detach().numpy().copy()
    return models, curves


def width(pred):
    return float(np.diff(np.sort(pred, axis=1)[:, -2:], axis=1).sum())


def development(first, coef, n=8):
    widths = []
    for i in range(n):
        for k in range(8):
            seed = first + i
            events = release(
                seed,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                x.truth(seed, k),
                seed,
                schedule(seed, k),
            )
            ar, _ = transfer(events, k % 2, damage(seed, k, variant(first, k, i)))
            fixed = moments(initial(ar, coef))
            for event in events:
                pre = prepare(event, x.law(k % 2))
                masks = q.bits(event)
                pred, _ = votes(fixed, masks, pre)
                idx = q.rank(pred.max(2).sum(1))
                widths.append(width(pred[idx]))
                row, known = q.tools.observe(event, pre, idx)
                _, fixed, _, _ = transition(
                    fixed, row, masks[idx], q.v.packet(row, known, pre[2])
                )
    assert len(widths) == 160 * n
    return float(np.quantile(widths, 0.1))


class Arm:
    def __init__(self, p, ar, w, tag):
        self.v = MASS[:, None, None] * moments(p)
        self.scale, self.lag, self.fade = params(w[:3])
        self.weights = w
        self.tag = tag
        self.last = [2 * int(u[2]) - 1 for u in ar[-2:]]
        self.anchor = moments(p) if tag == "readout" else None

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
        total = u.sum(0)
        y = visible(total, mask).ravel() @ pack[2]
        w = u[:, 0].sum(1)
        self.posterior = w
        self.belief = groups(w)
        self.evidence = mass.sum()
        self.k = keep(self.tag, self.weights, a.sum(1), w, self.evidence)
        u = reduce_moments(u, self.k)
        v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
        z = (1 - self.fade) * v + self.fade * MASS[:, None, None] * v.sum(0)
        self.last = self.last[-2:] + [2 * int(row[6]) - 1]
        g = np.array(self.last[::-1])
        off = self.scale * SIDES[:, None]
        left = z[:3, 1].copy()
        right = z[:3, 2].copy()
        z[:3, 1] = 0.16 * left + off * right
        z[:3, 2] = 0.16 * right + off * left
        z[3:, 1:3] *= (0.16 + self.lag * np.r_[g, -g])[:, None, None]
        self.v = z
        return y

    def snap(self, y):
        return (self.v.tobytes(), y.tobytes(), tuple(self.last), self.belief.tobytes())


class Hard:
    def __init__(self, p, ar, w):
        self.left = Arm(p, ar, w, "cut")
        self.right = Arm(p, ar, w, "joint")
        self.w = w

    def see(self, row, mask, pack):
        prior = self.right.v[:, 0].sum(1)
        self.zero = self.left.see(row, mask, pack)
        self.one = self.right.see(row, mask, pack)
        # Posterior hypothesis masses, before diffusion and fading.
        self.k = keep(
            "memory", self.w, prior, self.right.posterior, self.right.evidence
        )
        self.belief = self.right.belief
        self.evidence = self.right.evidence
        return self.one if self.k >= 0.5 else self.zero

    def snap(self, y):
        return self.left.snap(self.zero), y.tobytes(), self.right.snap(self.one), self.k


def replay(ar, coef, models, certain, entries):
    b = Hard(initial(ar, coef, certain), ar, models["memory"])
    return [b.snap(b.see(*e[:3])) for e in entries]


def run(seed, k, kind, interrupt, coef, flips, models, threshold=0.0, assign=schedule):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    w = models["memory"]
    bank = {
        "memory": Hard(p, ar, w),
        "adjust": Exact(p, ar, models["adjust"], "adjust"),
        "coupled": Coupled(p, ar, models["coupled"]),
        "external": Blend(p, ar, models["external"]),
    }
    near = []
    trace = []
    b = bank["memory"]
    fixed = moments(p)
    left = Exact(p, ar, w, "cut")
    right = Exact(p, ar, w, "joint")
    entries = []
    prob = []
    error = nll = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        near.append(width(pred[i]) <= threshold)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        z = right.p * d.like(row, mask)[None]
        u = z.sum((1, 2, 3)) / z.sum()
        f = np.array(
            [1.0, 2 * z.sum() - 1, u @ u, abs(u - right.p.sum((1, 2, 3))).sum()]
        )
        pred["one"] = right.see(row, mask, pack)
        pred["zero"] = left.see(row, mask, pack)
        pred["direct"] = pred["one" if f @ w[3:] >= 0 else "zero"]
        y = pred["memory"]
        error = max(
            error,
            float(abs(pred["direct"] - y).max()),
            float(abs(b.k - 1 / (1 + np.exp(-f @ w[3:])))),
            *(
                float(abs(side.v - np.stack([moments(v) for v in full.p])).max())
                for side, full in ((b.left, left), (b.right, right))
            ),
        )
        assert error < 1e-10 and q.rank(y) == q.rank(pred["direct"])
        trace.append(b.k)
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    bins = np.zeros((2, 10), dtype=int)
    for e, close, v in zip(entries, near, trace, strict=True):
        ans = e[0][4].index(e[0][1].checked)
        hits = [
            q.rank(e[3][tag]) == ans
            for tag in ("memory", "one", "zero", "external", "adjust", "coupled")
        ]
        bins[int(not close)] += [
            1,
            *hits,
            hits[1] or hits[2],
            q.rank(e[3]["one"]) != q.rank(e[3]["zero"]),
            v >= 0.5,
        ]
    assert bins[:, 1].sum() == out["scores"]["memory"][2]
    out["bins"] = bins.tolist()
    labels = pattern[3:23]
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
        mixed=evaluate(prob, labels),
        after_first=evaluate(prob[1:], labels[1:]),
        first_id=evaluate(prob[:1], labels[:1]),
        cause=int(labels[0]),
        nll=nll,
        retain=trace,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    threshold = development(first + 70000, fit[1])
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
                threshold,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "threshold": threshold,
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
