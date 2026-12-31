"""Cross random and matched acquisition with the sign of the relation update."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_lilacbirchfinch import Adjust
from rtm_repair_memodaydory_olivecliffjay import (
    FAMILIES,
    State,
    a,
    base_loss,
    check_grad,
    classify,
    damage,
    duplicate,
    evaluate,
    forward,
    initial,
    m,
    make_bank,
    moments,
    prepare,
    q,
    recover,
    release,
    routes,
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
from rtm_repair_memodaydory_willowcoastrobin import (
    Filter,
    answers,
    d,
    features,
    own,
    prefix,
    read,
)

SEEDS = range(321301001, 321301009)


def training(seed, i, k, flips, coef, pattern_ids):
    events = release(
        seed,
        k,
        q.u.KINDS[(i + k) % 4],
        (i + k) % 8 >= 4,
        x.truth(seed, k),
        seed,
        pattern_ids,
    )
    archive, logs = transfer(events, k % 2, flips)
    inputs = prefix(archive)
    bank = [Filter(archive, coef, j, verify=False) for j in ("once", "discard")]
    start = bank[0].prior()
    examples = []
    fixed = moments(start)
    for event in events:
        pre = prepare(event, x.law(k % 2))
        pred, _ = votes(fixed, q.bits(event), pre)
        idx = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, int(idx))
        mask = np.asarray(q.bits(event)[idx], dtype=bool)
        obs = d.like(row, mask)
        pack = q.v.packet(row, known, pre[2])
        _, fixed, _, _ = transition(fixed, row, mask, pack)
        inputs.append(features(obs, row[6], False))
        z = np.array([(b.prior() * obs).sum() for b in bank])
        post = np.stack([b.advance([obs], row[6]) for b in bank])
        ans = np.stack([read(p, mask, pack) for p in post])
        tab = np.asarray(pack[2])
        ref = answers(
            torch.from_numpy(post), torch.from_numpy(mask), torch.from_numpy(tab)
        ).numpy()
        assert np.max(abs(ref - ans)) < 1e-10
        examples.append((obs, mask, tab, z, ans))
        logs.append((row, {"memory": ans[0]}))
    own.grade([logs])
    target = np.eye(4)[[row[4].index(row[1].checked) for row, _ in logs[4:]]]
    return (
        start,
        *(np.stack(z) for z in zip(*inputs, strict=True)),
        *(np.stack(z) for z in zip(*examples, strict=True)),
        target,
    )


def matched(first, coef, n, assign=schedule):
    rows = [
        training(
            first + i,
            i,
            k,
            damage(first + i, k, variant(first, k, i)),
            coef,
            assign(first + i, k),
        )
        for i in range(n)
        for k in range(8)
    ]
    return [torch.from_numpy(np.stack(z)) for z in zip(*rows, strict=True)]


@torch.enable_grad()
def fit(data, random_only=False, steps=24):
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

    for tag in ("memory",) if random_only else FAMILIES:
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


def train(first, coef, n=8):
    models, curves = fit(matched(first, coef, n))
    other, trace = fit(samples(first, coef, n), True)
    models.update(random=other["memory"], baseline=other["adjust"])
    curves["random"] = trace
    return models, curves


def flip(w):
    ret = w.copy()
    ret[48:72] *= -1
    return ret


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
    core = models["baseline"]
    bank["randadjust"] = Adjust(p, ar, core, "adjust")
    for name, mode in (
        ("random", "memory"),
        ("randrev", "reverse"),
        ("randoff", "blind"),
    ):
        bank[name] = State(p, ar, core, models["random"], mode, 1.0)
    mirrors = {
        "reverse": State(
            p, ar, models["adjust"], flip(models["memory"]), "memory", 1.0
        ),
        "randrev": State(p, ar, core, flip(models["random"]), "memory", 1.0),
    }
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
        for key, state in mirrors.items():
            alt = state.see(row, mask, pack)
            assert (
                np.array_equal(alt, pred[key])
                and np.array_equal(state.h, bank[key].h)
                and np.array_equal(state.p, bank[key].p)
            )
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
