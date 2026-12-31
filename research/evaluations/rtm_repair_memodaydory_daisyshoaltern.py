"""Compare actual rechecks chosen for archive evidence and for answer accuracy."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_firriverfinch as e
import torch
from rtm_repair_memodaydory_firriverfinch import a, agree, b, prior, rank, targets

SEEDS = range(346301001, 346301009)
POLICIES = ("trust", "greedy", "safe", "off", "wide", "calculator", "first")
ALL = POLICIES + ("skip",)


def visible(p, ar, seq):
    return a.pending(p, ar, [(*item, {"blank": np.zeros(4)}) for item in seq])[0]


def prefix(p, ar, seq, core, parts, kind, gamma):
    # Only the past prefix is available. Fill unused slots with neutral likelihoods.
    yes, no, initial = parts
    t = len(seq)
    assert 2 <= t < 20
    inputs = list(visible(p, ar, seq + [seq[-1]] * (20 - t)))
    inputs[1][:, 4 + t :] = 0
    inputs[3][:, t:] = 1.0
    inputs[4][:, t:] = False
    inputs[5][:, t:] = 0.25
    inputs[7] = inputs[3]
    data = [
        torch.cat([yes, no]),
        *(None if u is None else torch.cat([u, u]) for u in inputs[1:]),
    ]
    logits = initial
    idx = 0

    class Ready(Exception):
        pass

    def capture(f, score, alpha, effect, state, obs, **kw):
        nonlocal logits, idx
        if idx == t:
            raise Ready(state.numpy().copy(), logits.sigmoid().item())
        u, v = (state * obs[:, None]).sum((1, 2, 3, 4)).log().chunk(2)
        logits = logits + (u - v)
        s = logits.sigmoid() - initial.sigmoid()
        idx += 1
        return b.modify(f, torch.cat((s, -s))[:, None, None], alpha)

    try:
        b.forward(data, core, kind, gamma, op=capture)
    except Ready as snapshot:
        return snapshot.args
    raise AssertionError("prefix length")


def answer(state, mask, ev, tab):
    mass = state * np.stack([ev, a.q.swap(ev, mask)])[None, None]
    z = mass.sum((1, 2, 3, 4))
    p = mass.sum(1)
    combined = p[:, 0] + np.where(mask[None, :, None], p[:, 1, :, ::-1], p[:, 1])
    scores = combined.reshape(2, 20) @ tab
    assert abs(scores.sum(-1) - z).max() < 1e-10
    return z, scores


def evaluate(snapshot, mask, regular, menus):
    state, w = snapshot
    weights = np.array([w, 1 - w])
    z, probs = answer(state, mask, *regular)
    total = weights @ z
    prior0 = w * z[0] / total
    rows = []
    for menu in menus:
        entries = [answer(state, mask, ev, tab) for ev, tab in menu]
        assert abs(sum(x[0] for x in entries) - z).max() < 1e-10
        assert abs(sum(x[1] for x in entries) - probs).max() < 1e-10
        score = hit = proper = 0.0
        replies = []
        for likelihood, joints in entries:
            mass = weights @ likelihood
            if mass == 0:
                replies.append(None)
                continue
            trust = w * likelihood[0] / mass
            conditional = weights @ joints / mass
            score += mass * (trust - prior0) ** 2
            hit += mass * conditional.max()
            proper += mass * float(conditional @ conditional)
            replies.append([float(trust), conditional.tolist()])
        rows.append(
            [float(score / total), float(hit / total), float(proper / total), replies]
        )
    return {"initial": float(w), "base": float(prior0), "menus": rows}


def pick(info, columns):
    choices = [0, 1, 2]
    for column in columns:
        best = max(info["menus"][j][column] for j in choices)
        choices = [j for j in choices if info["menus"][j][column] >= best - 1.0e-12]
    return choices[0]


def policies(p, ar, seq, coef, models, fits, mask, regular, menus, incumbent):
    parts = prior.split([ar], coef)
    tables = {}
    for tag, kind, g in (
        ("trust", "flat", fits["flat"][0]),
        ("off", "flat", 0),
        ("wide", "full", fits["full"][0]),
    ):
        s = prefix(p, ar, seq, models["adjust"], parts, kind, g)
        tables[tag] = evaluate(s, mask, regular, menus)
    actions = {k: pick(tables[k], [0, 1]) for k in tables}
    actions.update(
        greedy=pick(tables["trust"], [1]),
        safe=pick(tables["trust"], [1, 0]),
        first=0,
        calculator=incumbent,
    )
    return actions, tables


def observe(seed, k, kind, interrupt, coef, flips, models, fits, selector):
    pattern = a.schedule(seed, k)
    events = a.release(seed, k, kind, interrupt, a.x.truth(seed, k), seed, pattern)
    ar, logs = a.transfer(events, k % 2, flips)
    p = a.initial(ar, coef)
    fixed = a.moments(p)
    bank = a.model.make_bank(p, ar, models, a.PATHS, a.r.State)
    stream = []
    replies = {}
    info = None
    for t, event in enumerate(events):
        board, scout, service, _, masked = event
        pre = a.prepare(event, a.x.law(k % 2))
        masks = a.q.bits(event)
        table, _ = a.votes(fixed, masks, pre)
        i = a.q.rank(table.max(2).sum(1))
        row, known = a.q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = a.q.v.packet(row, known, pre[2])
        record = row, mask, pack
        _, fixed, _, mass = a.transition(fixed, *record)
        y = row[7][1]
        assert abs(mass - table[i, y].sum()) < 1e-10
        if info is None:
            if a.surprise(t, mass):
                cells, menus = a.panels(
                    board, scout, masked, *pre[:2], i, y, pre[2][:, i, y], pre[4]
                )
                old = a.decide(bank, mask, menus, models, a.choose)[0]["calculator"]
                actions, tables = selector(
                    p,
                    ar,
                    stream,
                    coef,
                    models,
                    fits,
                    mask,
                    (row[3], pack[2]),
                    menus,
                    old,
                )
                assert set(actions) == set(POLICIES) and not service.verify.used
                bits = {}
                for tag in POLICIES:
                    action = actions[tag]
                    bit = service.verify.ask(tag, cells[action])
                    assert bit == bits.setdefault(action, bit)
                    ev, tab = menus[action][bit]
                    replies[tag] = ((*row[:3], ev, *row[4:]), mask, (ev, known, tab))
                assert set(actions) == service.verify.used
                info = {"t": t, "tables": tables, "actions": actions, "bits": bits}
            else:
                for tag in a.READERS:
                    bank[tag].see(*record)
        stream.append(record)
    assert len(stream) == 20
    return p, ar, logs, stream, info, replies


def acquire(first, coef, models, fits, n, selector):
    groups = {k: [] for k in ALL}
    sealed = []
    context = []
    for i, k in product(range(n), range(8)):
        seed = first + i
        flips = a.model.damage(seed, k, a.model.variant(first, k, i))
        p, ar, logs, stream, info, replies = observe(
            seed,
            k,
            a.q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            flips,
            models,
            fits,
            selector,
        )
        common = visible(p, ar, stream)
        for key in ALL:
            seq = list(stream)
            if key in replies:
                seq[info["t"]] = replies[key]
            data = visible(p, ar, seq) if key in replies else common
            groups[key].append((*data[:7], common[3], None))
            if key == "trust":
                sealed.append((logs, seq))
        context.append((info, tuple(map(bool, flips)), ar))
    data = {
        k: [torch.cat(x) if x[0] is not None else None for x in zip(*v, strict=True)]
        for k, v in groups.items()
    }
    return data, sealed, context


def cross(groups, models, parts, fits, ctx):
    answers = {}
    trusts = {}
    errors = []
    core = models["adjust"]
    for key, data in groups.items():
        values = {}
        post = {}
        for tag, kind, gamma in (
            ("memory", "flat", fits["flat"][0]),
            ("off", "flat", 0),
            ("wide", "full", fits["full"][0]),
        ):
            y, w, *_ = e.simulate(data, core, kind, parts, gamma)
            values[tag] = y
            post[tag] = w
        values["adjust"] = b.forward(data, core, "full", 0)
        values["calculator"] = a.r.forward(
            data, core, torch.from_numpy(models["calculator"]), "stateless", 1.0
        )
        for val in values.values():
            rank(val)
        for i, (info, _, _) in enumerate(ctx):
            if info is None:
                continue
            t = info["t"]
            for reader, record in info["tables"].items():
                if reader not in post:
                    continue
                if key == "skip":
                    assert abs(post[reader][i, t].item() - record["base"]) < 1e-10
                    continue
                choice = info["actions"][key]
                bit = info["bits"][choice]
                trust, vec = record["menus"][choice][3][bit]
                assert abs(post[reader][i, t].item() - trust) < 1e-10
                assert abs(post[reader][i, t - 1].item() - record["initial"]) < 1e-10
                err = (
                    (values[reader][i, t] - data[0].new_tensor(vec)).abs().max().item()
                )
                assert err < 1e-10 and a.q.rank(np.array(vec)) == a.q.rank(
                    values[reader][i, t].numpy()
                )
                errors.append(err)
        answers[key] = values
        trusts[key] = post
    mask = torch.tensor(
        [[info is None or t < info["t"] for t in range(20)] for info, _, _ in ctx]
    )
    for key, values in answers.items():
        for reader, y in values.items():
            errors.append(agree(y[mask], answers["skip"][reader][mask]))
    return answers, trusts, errors


def study(seeds, selector=policies):
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    fits, count = e.train(first + 80000, coef, models, n)
    gamma = fits["flat"][0]
    datasets, sealed, ctx = acquire(first, coef, models, fits, n, selector)
    data = datasets["trust"]

    def replay(corrected):
        archives = []
        for _, flips, ar in ctx:
            if corrected:
                ar = [
                    (q, y ^ int(bit), c)
                    for (q, y, c), bit in zip(ar, flips, strict=True)
                ]
            archives.append(ar)
        priors = prior.split(archives, coef)
        result = e.simulate(data, core, "flat", priors, gamma)
        certain = b.forward([priors[0], *data[1:]], core, "flat", 0)
        return priors, result, certain, b.fingerprint([*result[:4], certain])

    old = replay(False)
    new = replay(True)
    for tag, reference in ((False, old), (True, new)):
        repeated = replay(tag)
        assert reference[-1] == repeated[-1] and reference[1][-1] == repeated[1][-1]
        assert torch.equal(reference[1][0], repeated[1][0])
    parts = old[0]
    y, w, components, logratio, _ = old[1]
    off, w0, comp0, _, _ = e.simulate(data, core, "flat", parts, 0)
    y2, w2, comp2 = e.dense(data, core, parts, gamma)
    pp = prior.branches(data, core, "flat", parts)
    ref, rw = prior.predict(pp, 1)
    errors = [
        agree(y, y2),
        agree(components, comp2),
        (w - w2).abs().max().item(),
        agree(y[:, :1], off[:, :1]),
        agree(off, ref),
        agree(comp0, torch.cat(pp[:2])),
        (rw - w0).abs().max().item(),
    ]
    pred = {
        "memory": y,
        "feedback_off": off,
        "trust_only": old[2],
        "repair_only": new[1][0],
        "fixed": new[2],
        "transition_only": e.mix(components, w0),
        "read_only": e.mix(comp0, w),
    }
    for key, g in (("negative", -gamma), ("plus", 4), ("minus", -4)):
        pred[key] = e.simulate(data, core, "flat", parts, g)[0]
    for kind in b.KINDS:
        pred[kind + "_off"] = b.forward(data, core, kind, 0)
        if kind == "flat":
            continue
        pred[kind + "_same"] = e.simulate(data, core, kind, parts, gamma)[0]
        pred[kind + "_fit"] = e.simulate(data, core, kind, parts, fits[kind][0])[0]
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    for tag in ("adjust", "calibrated"):
        pred[tag] = a.r.forward(
            data, models[tag], torch.zeros(80, dtype=y.dtype), "memory", 1.0
        )
    errors.append(agree(pred["full_off"], pred["adjust"]))
    assert max(errors) < 1.0e-10
    for val in pred.values():
        rank(val)
    values, trusts, checks = cross(datasets, models, parts, fits, ctx)
    for key, name in (
        ("memory", "memory"),
        ("off", "feedback_off"),
        ("wide", "full_fit"),
        ("calculator", "legacy_calculator"),
        ("adjust", "adjust"),
    ):
        checks.append(agree(values["trust"][key], pred[name]))
    assert max(checks) < 1e-10
    errors.append(max(checks))
    gold = targets(sealed, y)
    return {
        "training": fits,
        "checks": count,
        "errors": errors,
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "gold": gold.tolist(),
        "prior": parts[2].sigmoid().tolist(),
        "trust": w.tolist(),
        "evidence": logratio.tolist(),
        "restored": [old[-1], new[-1], old[1][-1], new[1][-1]],
        "audits": [info for info, _, _ in ctx],
        "crossed": {
            k: {n: p.tolist() for n, p in v.items()} for k, v in values.items()
        },
        "trust_grid": {
            k: {n: p.tolist() for n, p in v.items()} for k, v in trusts.items()
        },
        "histories": [
            [info["t"] if info else -1, any(flips)] for info, flips, _ in ctx
        ],
        "damage": [sum(flips) for _, flips, _ in ctx],
        "fit": coef.tolist(),
        "weights": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
