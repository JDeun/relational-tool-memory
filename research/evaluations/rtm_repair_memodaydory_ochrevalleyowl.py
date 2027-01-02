"""Compare learned response-specific trust to its training mean and inversion."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_eveningcoastlark import (
    Exact as Original,
)
from rtm_repair_memodaydory_goldcliffchat import Blend
from rtm_repair_memodaydory_goldcliffchat import mixture_loss as baseline
from rtm_repair_memodaydory_quietbirchhawk import dataset
from rtm_repair_memodaydory_willowcoastrobin import (
    GROUP,
    MASS,
    SIDES,
    a,
    answers,
    classify,
    damage,
    evaluate,
    initial,
    m,
    moments,
    prepare,
    q,
    release,
    samples,
    schedule,
    score,
    transfer,
    transition,
    variant,
    votes,
    x,
)

SEEDS = range(310901001, 310901009)


from rtm_repair_memodaydory_stillwoodfinch import Exact, Mix, replay


def mixture_loss(data, w, mode, history=None):
    if mode not in ("memory", "tied"):
        return baseline(data, w, "memory" if mode == "preserve" else mode)
    p, e, _, obs, masks, tabs, _, _, target = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    strength, lag, fade = w[:3].sigmoid() * p.new_tensor([0.8, 0.8, 0.5])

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
        k = (f @ w[3:]).sigmoid()[:, None, None, None, None]
        if history is not None:
            history.append(k.detach().numpy().copy())
        next_fade = fade * (k if mode == "tied" else 1 - k)
        errors.append((y - target[:, t]).square().sum(1).mean())
        row = post.sum(-1, keepdim=True)
        den = row.sum(1, keepdim=True)
        approx = (
            row
            * post.sum(1, keepdim=True)
            / torch.where(den > 0, den, torch.ones_like(den))
        )
        post = k * post + (1 - k) * approx
        z = (1 - next_fade) * post + next_fade * post.sum(1, keepdim=True) * prior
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
        state = ((1 + rho) * z + (1 - rho) * z.flip(-1)) / 2
    return torch.stack(errors).mean()


@torch.enable_grad()
def train(first, coef, n=8, assign=schedule):
    data = samples(first, coef, n, assign)
    models = {}
    curves = {}
    for key, count in (
        ("memory", 7),
        ("tied", 7),
        ("preserve", 7),
        ("external", 7),
        ("adjust", 7),
        ("cut", 3),
        ("joint", 3),
    ):
        z = torch.zeros(count, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            loss = mixture_loss(data, z, key)
            curves[key].append(loss.item())
            loss.backward()
            opt.step()
        models[key] = z.detach().numpy().copy()
    history = []
    mixture_loss(data, torch.from_numpy(models["memory"]), "memory", history)
    level = float(np.mean(history))
    assert 0.0 < level < 1.0
    for tag in ("half", "const", "inverted"):
        w = models["memory"].copy()
        if tag == "inverted":
            w[3:] *= -1
        else:
            w[3:] = 0.0
            if tag == "const":
                w[3] = np.log(level / (1 - level))
        models[tag] = w
    return models, curves


def run(seed, k, kind, interrupt, coef, flips, models, assign=schedule):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {"memory": Mix(p, ar, models["memory"], "memory")}
    for key in ("cut", "joint", "adjust", "preserve"):
        bank[key] = Original(p, ar, models[key], key)
    bank["tied"] = Exact(p, ar, models["tied"], "tied")
    for tag in ("nofade", "nokeep"):
        bank[tag] = Exact(p, ar, models["memory"], tag)
    bank["external"] = Blend(p, ar, models["external"])
    for name in ("half", "const", "inverted"):
        bank[name] = Exact(p, ar, models[name])
    trace = []
    b = bank["memory"]
    fixed = moments(p)
    ref = Exact(p, ar, models["memory"])
    entries = []
    prob = []
    error = nll = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        pred["direct"] = ref.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(pred["direct"] - y).max()),
            float(abs(b.v - np.stack([moments(z) for z in ref.p])).max()),
            float(abs(b.belief - ref.belief).max()),
        )
        assert q.rank(y) == q.rank(pred["direct"]) and error < 1e-10
        assert abs(b.k - ref.k) < 1e-10
        assert (
            ref.p.min() >= -1e-12
            and abs(ref.p.sum() - 1) < 1e-10
            and abs(b.rate - ref.rate) < 1e-10
        )
        assert bank["half"].k == 0.5
        trace.append([b.k, b.rate])
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    labels = pattern[3:23]
    data = dataset(p, ar, entries)
    target = data[-1].numpy()[0]
    check = {}
    for mode, w in models.items():
        y = np.stack([r[3][mode] for r in entries])
        check[mode] = abs(
            float(((y - target) ** 2).sum(1).mean())
            - mixture_loss(
                data,
                torch.from_numpy(w),
                "memory" if mode in ("half", "const", "inverted") else mode,
            ).item()
        )
    assert max(check.values()) < 1e-10
    out["alignment"] = max(check.values())
    out["level"] = bank["const"].k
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
