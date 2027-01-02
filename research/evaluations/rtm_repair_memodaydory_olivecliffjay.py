"""Learn how much posterior feedback to keep, supervised by future observed replies."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_lilacbirchfinch import (
    State as Core,
)
from rtm_repair_memodaydory_lilacbirchfinch import (
    duplicate,
    make_bank,
    recover,
)
from rtm_repair_memodaydory_riverfirtern import (
    GROUP,
    MASS,
    SIDES,
    a,
    base_loss,
    check_grad,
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
    snapshot,
    transfer,
    transition,
    variant,
    votes,
    x,
)

SEEDS = range(320901001, 320901009)

FAMILIES = {
    "memory": ("memory", 1.0),
    "feedonly": ("late", 1.0),
    "writeonly": ("memory", 0.0),
    "output": ("late", 0.0),
    "flat": ("stateless", 1.0),
}


def forward(data, core, w, mode, ratio, trace=None, losses=None):
    p, e, _, obs, masks, tabs, _, _, _ = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    result = []
    h = p.new_zeros((len(p), 9, 4))
    for t in range(20):
        mass = state * obs[:, t, None]
        z = mass.sum((1, 2, 3, 4))
        post = mass / z[:, None, None, None, None]
        c = post.sum(-1)
        now = c.sum((2, 3))
        prev = state.sum((2, 3, 4))
        avg = post[..., 1].sum(1) / c.sum(1).clamp_min(1e-100)
        delta = post[..., 1] / c.clamp_min(1e-100) - avg[:, None]
        signs = (c * delta * (2 * avg[:, None] - 1)).sum((2, 3)) / now.clamp_min(1e-100)
        power = (c * delta.square()).sum((2, 3)) / now.clamp_min(1e-100)
        v = post[:, :, 0] + torch.where(
            masks[:, t, None, :, None], post[:, :, 1].flip(-1), post[:, :, 1]
        )
        mass_answer = v.flatten(2) @ tabs[:, t]
        cond = mass_answer / now.clamp_min(1e-100)[..., None]
        base = mass_answer.sum(1, keepdim=True)
        features = torch.cat(
            [
                torch.stack(
                    [
                        torch.ones_like(now),
                        (2 * z[:, None] - 1).expand_as(now),
                        now,
                        now - prev,
                    ],
                    2,
                ),
                base.expand_as(cond),
            ],
            2,
        )
        relation = torch.cat([signs[..., None], power[..., None], cond - base], 2)
        relation = relation / (0.0001 + relation.square()).sqrt()
        raw = features @ w[:32].view(8, 4) + h @ w[32:48].view(4, 4)
        view = (raw + (1 + h) * (relation @ w[48:72].view(6, 4))).tanh()
        tilt = (view @ w[72:76]).exp()
        if losses is not None:
            losses.append(-z.log().mean())
        factor = tilt / (tilt * now).sum(1, keepdim=True)
        ans = ((now * factor)[:, :, None] * cond).sum(1)
        result.append(ans)
        if mode == "stateless":
            h = torch.zeros_like(view)
        else:
            h = raw.tanh() if mode == "late" else view
        info = torch.stack(
            (
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - prev).abs().sum(1),
            ),
            1,
        )
        forget = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
            :, None, None, None, None
        ]
        fraction = ratio * (info @ w[76:]).sigmoid()[:, None]
        carried = post * (1 + fraction * (factor - 1))[:, :, None, None, None]
        u = (1 - forget) * carried + forget * carried.sum(1, keepdim=True) * prior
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


@torch.enable_grad()
def train(first, coef, n=8, steps=24):
    data = samples(first, coef, n)
    models = {}
    curves = {}
    for key in ("joint", "adjust", "external", "cut"):
        w = torch.zeros(
            3 if key in ("joint", "cut") else 7, dtype=torch.float64, requires_grad=True
        )
        opt = torch.optim.Adam([w], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            loss = base_loss(data, w, key)
            curves[key].append(loss.item())
            loss.backward()
            opt.step()
        models[key] = w.detach().numpy().copy()

    for tag in FAMILIES:
        w = (
            0.2 * torch.sin(1.7 * torch.arange(1, 77, dtype=torch.float64))
        ).requires_grad_()
        w = torch.cat((w.detach(), w.new_zeros(4))).requires_grad_()
        opt = torch.optim.Adam([w], lr=0.03)
        curves[tag] = []

        def risk(z, which=tag):
            losses = []
            y = forward(data, models["adjust"], z, *FAMILIES[which], losses=losses)
            return (y - data[-1]).square().sum(-1).mean() + 0.25 * torch.stack(
                losses
            ).mean()

        for _ in range(steps):
            opt.zero_grad()
            loss = risk(w)
            curves[tag].append(loss.item())
            loss.backward()
            opt.step()
        if tag == "memory":
            curves["grad"] = check_grad(risk, w)
        models[tag] = w.detach().numpy().copy()
    return models, curves


class State(Core):
    def __init__(self, p, ar, core, w, mode, ratio):
        super().__init__(p, ar, core, w[:76], mode, ratio)
        self.intensity = w[76:]
        self.control = ratio

    def read(self, features):
        f, _, post, _ = features
        cues = np.array([1.0, f[0, 1], post @ post, abs(f[:, 3]).sum()])
        alpha = 1 / (1 + np.exp(-cues @ self.intensity))
        self.ratio = {0.0: 0.0, 0.5: 0.5, 1.0: alpha, -1.0: 1 - alpha}[self.control]
        return super().read(features)


def routes():
    return {
        **{tag: (tag, *cfg) for tag, cfg in FAMILIES.items()},
        "disable": ("memory", "late", 1.0),
        "nofeed": ("memory", "memory", 0.0),
        "neither": ("memory", "late", 0.0),
        "reverse": ("memory", "reverse", 1.0),
        "half": ("memory", "memory", 0.5),
        "contrary": ("memory", "memory", -1.0),
        "off": ("memory", "blind", 1.0),
    }


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    assign=schedule,
    paths_fn=routes,
    cls=State,
    execute=forward,
):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    paths = paths_fn()
    bank = make_bank(p, ar, models, paths, cls)
    fixed = moments(p)
    ref = bank["memory"]
    entries = []
    prob = []
    fractions = []
    alternative = 0.0
    error = nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        y = pred["memory"]
        fractions.append(float(ref.ratio))
        alternative -= float(np.log(bank["half"].evidence))
        if t == 0:
            assert np.array_equal(y, pred["disable"]) and np.array_equal(
                y, pred["nofeed"]
            )
        prob.append(ref.belief)
        nll -= float(np.log(ref.evidence))
        entries.append((row, mask, pack, pred, snapshot(ref, y, ref.h)))
    error = max(error, duplicate(p, ar, entries, models, paths, execute))
    out, rows = score([(logs, entries)], {key: (0, key) for key in entries[0][3]})

    out["later"] = q.a.summary(rows[1:], tuple(entries[0][3]))
    out["posthalf"] = q.a.summary(rows[10:], tuple(entries[0][3]))
    labels = pattern[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = recover(clean, coef, models, True, entries, paths, cls)
    assert before == recover(
        ar, coef, models, False, entries, paths, cls
    ) and good == recover(clean, coef, models, True, entries, paths, cls)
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
        alternative=alternative,
        fractions=fractions,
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
