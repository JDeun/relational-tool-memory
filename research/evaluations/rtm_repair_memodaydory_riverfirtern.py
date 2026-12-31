"""Separate persistent neural routing from nonlinear readout with matched evidence."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_goldcliffchat import (
    Blend,
)
from rtm_repair_memodaydory_goldcliffchat import (
    Exact as Adjust,
)
from rtm_repair_memodaydory_goldcliffchat import (
    mixture_loss as base_loss,
)
from rtm_repair_memodaydory_willowcoastrobin import (
    GROUP,
    MASS,
    SIDES,
    Exact,
    a,
    classify,
    d,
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

SEEDS = range(316101001, 316101009)
FAMILIES = ("memory", "late", "blind", "stateless")


def design(data, w):
    p, e, _, obs, masks, tabs, _, _, _ = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    scale, lag, fade = torch.tensor(w).sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    result = []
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
        result.append((features, relation, now, cond))
        u = (1 - fade) * post + fade * post.sum(1, keepdim=True) * prior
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
    return result


def sequence(batch, w, tag, trace=None):
    U, W, R, o = w[:32].view(8, 4), w[32:48].view(4, 4), w[48:72].view(6, 4), w[72:]
    h = w.new_zeros((len(batch[0][0]), 9, 4))
    predictions = []
    for f, r, p, cond in batch:
        if tag == "blind":
            r = torch.zeros_like(r)
        raw = f @ U + h @ W
        neutral = raw.tanh()
        view = (raw + (1 + h) * (r @ R)).tanh()
        weights = p * (view @ o).exp()
        pred = (weights[..., None] * cond).sum(1) / weights.sum(1, keepdim=True)
        predictions.append(pred)
        h = neutral if tag == "late" else view
        if tag == "stateless":
            h = torch.zeros_like(view)
        if trace is not None:
            trace.append(h.detach().numpy())
    return torch.stack(predictions, 1)


def check_grad(loss, w):
    grad = torch.autograd.grad(loss(w), w)[0]
    direction = torch.sin(
        torch.outer(
            torch.arange(1, 4, dtype=w.dtype),
            torch.arange(1, len(w) + 1, dtype=w.dtype),
        )
    )
    direction /= direction.norm(dim=1, keepdim=True)
    centered = torch.stack(
        [(loss(w + d * 1e-5) - loss(w - d * 1e-5)) / 2e-5 for d in direction]
    )
    err = float(abs(centered.detach() - direction @ grad).max())
    assert err < 1e-6
    return err


@torch.enable_grad()
def train(first, coef, n=8, steps=24, make=design, seq=sequence):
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
    features = make(data, models["joint"])
    for tag in FAMILIES:
        w = (
            0.2 * torch.sin(1.7 * torch.arange(1, 77, dtype=torch.float64))
        ).requires_grad_()
        opt = torch.optim.Adam([w], lr=0.03)
        curves[tag] = []

        def risk(z, which=tag):
            return (seq(features, z, which) - data[-1]).square().sum(-1).mean()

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


def encode(z, old, mass, tab, mask):
    weights = z.sum((1, 2, 3))
    den = z.sum(-1)
    mean = z[..., 1].sum(0) / np.maximum(1e-100, den.sum(0))
    diff = z[..., 1] / np.maximum(den, 1e-100) - mean
    visible = z[:, 0] + np.where(
        np.asarray(mask)[None, :, None], z[:, 1, :, ::-1], z[:, 1]
    )
    weighted = visible.reshape(9, -1) @ tab
    base = weighted.sum(0)
    cond = weighted / np.maximum(1e-100, weights[:, None])
    f = np.column_stack(
        [
            np.ones(9),
            np.full(9, 2 * mass - 1),
            weights,
            weights - old,
            np.tile(base, (9, 1)),
        ]
    )
    avg = den / np.maximum(1e-100, weights[:, None, None])
    r = np.column_stack(
        [
            (avg * diff * (2 * mean - 1)).sum((1, 2)),
            (avg * diff**2).sum((1, 2)),
            cond - base,
        ]
    )
    return f, r / np.hypot(0.01, r), weights, cond


def cell(features, h, w, tag):
    f, r, p, cond = features
    if tag == "blind":
        r = r * 0
    if tag == "reverse":
        r = -r
    if tag == "swap":
        r = np.roll(r, 1, 0)
    raw = f @ w[:32].reshape(8, 4) + h @ w[32:48].reshape(4, 4)
    neutral = np.tanh(raw)
    view = np.tanh(raw + (1 + h) * (r @ w[48:72].reshape(6, 4)))
    scores = view @ w[72:]
    weights = p * np.exp(scores - scores.max())
    y = (weights / weights.sum()) @ cond
    state = neutral if tag == "late" else view
    if tag == "stateless":
        state = np.zeros_like(view)
    return y, state


def posterior(ref, row, mask, pack, encoder=encode):
    mass = ref.p * d.like(row, mask)[None]
    prob = mass.sum()
    z = mass / prob
    old = ref.p.sum((1, 2, 3))
    args = encoder(z, old, prob, pack[2], mask)
    y = ref.see(row, mask, pack)
    assert abs(y - args[2] @ args[3]).max() < 1e-10
    return args, y, prob, z, old


def snapshot(ref, y, h):
    return ref.p.tobytes(), y.tobytes(), h.tobytes(), tuple(ref.history)


def replay(ar, coef, models, certain, entries, encoder=encode, step=cell):
    ref = Exact(initial(ar, coef, certain), ar, models["joint"])
    h = np.zeros((9, 4))
    result = []
    for row, mask, pack, *_ in entries:
        features = posterior(ref, row, mask, pack, encoder)[0]
        y, h = step(features, h, models["memory"], "memory")
        result.append(snapshot(ref, y, h))
    return result


def duplicate(p, ar, entries, models, make, seq):
    v = np.zeros((1, 24, 41))
    v[0, :, 40] = [2 * int(row[2]) - 1 for row in ar] + [
        2 * int(e[0][6]) - 1 for e in entries
    ]
    obs, masks, tabs = zip(
        *[(d.like(row, mask), mask, pack[2]) for row, mask, pack, *_ in entries],
        strict=True,
    )
    tensor = lambda t: torch.from_numpy(np.stack(t)[None])
    data = (
        torch.from_numpy(p[None]),
        torch.from_numpy(v),
        None,
        tensor(obs),
        tensor(masks).bool(),
        tensor(tabs),
        None,
        None,
        None,
    )
    batch = make(data, models["joint"])
    error = 0.0
    for key in FAMILIES:
        history = []
        y = seq(batch, torch.from_numpy(models[key]), key, history)[0].numpy()
        for i, entry in enumerate(entries):
            error = max(error, float(abs(y[i] - entry[3][key]).max()))
            if key == "memory":
                main = np.frombuffer(entry[4][2]).reshape(9, 4)
                error = max(error, float(abs(main - history[i][0]).max()))
                entry[3]["direct"] = y[i]
                assert q.rank(y[i]) == q.rank(entry[3]["memory"])
    assert error < 1e-10
    return error


def variants():
    return {
        **{t: (t, t) for t in FAMILIES},
        "off": ("blind", "memory"),
        "reverse": ("reverse", "memory"),
        "swap": ("swap", "memory"),
        "nostore": ("late", "memory"),
        "force": ("memory", "late"),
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
    encoder=encode,
    step=cell,
    make=design,
    seq=sequence,
):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {tag: Adjust(p, ar, models[tag], tag) for tag in ("cut", "adjust")}
    bank["external"] = Blend(p, ar, models["external"])
    ref = Exact(p, ar, models["joint"])
    fixed = moments(p)
    cases = variants()
    hidden = {key: np.zeros((9, 4)) for key in cases}
    entries = []
    prob = []
    distances = []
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
        features, pred["joint"], evidence, z, old = posterior(
            ref, row, mask, pack, encoder
        )
        prev = hidden["memory"]
        for tag, (mode, weight) in cases.items():
            pred[tag], hidden[tag] = step(features, hidden[tag], models[weight], mode)
        y = pred["memory"]
        pred = {"memory": y, **pred}
        if t == 0:
            assert np.array_equal(y, pred["nostore"])
        distances.append(
            [float(abs(y - pred[key]).max()) for key in ("nostore", "off", "joint")]
        )
        ids = np.arange(8, -1, -1)
        rev = np.asarray(pack[2]).reshape(10, 2, 4)[:, ::-1].reshape(20, 4)
        twin = encoder(z[ids, ..., ::-1], old[ids], evidence, rev, mask)
        check, h = step(twin, prev[ids], models["memory"], "memory")
        error = max(
            error,
            float(abs(y - check).max()),
            float(abs(hidden["memory"][ids] - h).max()),
        )
        assert error < 1e-10 and abs(y.sum() - 1) < 1e-10 and y.min() > -1e-10
        prob.append(ref.belief)
        nll -= float(np.log(evidence))
        entries.append((row, mask, pack, pred, snapshot(ref, y, hidden["memory"])))
    error = max(error, duplicate(p, ar, entries, models, make, seq))
    out, rows = score([(logs, entries)], {key: (0, key) for key in entries[0][3]})
    out["distance"] = distances
    out["posthalf"] = q.a.summary(rows[10:], tuple(entries[0][3]))
    labels = pattern[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries, encoder, step)
    assert before == replay(
        ar, coef, models, False, entries, encoder, step
    ) and good == replay(clean, coef, models, True, entries)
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
