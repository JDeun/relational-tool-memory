"""Resolve competing archive corrections after the only extra answer arrives."""

import json
from hashlib import sha256

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_clearhazelgull as full
import torch
from rtm_repair_memodaydory_hazelriverdove import (
    a,
    agree,
    archive,
    blocks,
    examples,
    learned,
    mix,
    old,
    rank,
    sample,
    targets,
    train,
)
from rtm_repair_memodaydory_maplehilltern import MASK, MASS
from rtm_repair_memodaydory_mosswillowauk import Shared, short_path
from rtm_repair_memodaydory_sandyelmauk import error

SEEDS = range(374101001, 374101009)
EPS = 1.0e-12


def normalize(v):
    total = v.sum(-1, keepdim=True)
    assert torch.isfinite(v).all() and v.min() >= 0 and total.min() > 0
    return v / total


def best(x):
    return (x >= x.amax(-1, keepdim=True) - EPS).to(torch.int8).argmax(-1)


def one(i, v):
    return torch.eye(6, dtype=v.dtype)[i]


def utility(q):
    # Expected change in Hamming loss minus the cost of modifying a record.
    m = q[..., 1:2] + q[..., 2:]
    return (2 * m - 1.125) @ q.new_tensor(MASK).T


def choice(q):
    order = torch.tensor([0, 2, 3, 4, 5, 1])
    return order[best(utility(q)[..., order])]


class Decision:
    name = "commit"

    def select(self, before, after):
        return one(choice(after), after)

    def controls(self, before, after):
        return dict(
            pre=one(choice(before), before),
            map=one(best(after), after),
            reverse=one(best(-utility(after)), after),
            disabled=after,
            **{
                f"fixed_{i}": one(torch.full_like(best(after), i), after)
                for i in range(6)
            },
        )


def flip(ar, bits):
    return [
        (table, y ^ int(bit), s) for (table, y, s), bit in zip(ar, bits, strict=True)
    ]


def prior(public, coef, check=False):
    weights = []
    components = []
    for ar in public:
        f = full.Filter(ar, coef, "memory", False, False)
        w = f.w
        p = np.stack([full.marginal(state) for state in f.b])
        if check:
            for m, ref in zip(MASK, p, strict=True):
                clean = a.initial(flip(ar, m), coef, True)
                assert np.max(np.abs(clean - ref)) < 1.0e-10
        weights.append(w)
        components.append(p)
    w, p = torch.from_numpy(np.stack(weights)), torch.from_numpy(np.stack(components))
    assert w.min() > 0 and p.shape == (len(public), 6, 2, 10, 2)
    assert (w.sum(1) - 1).abs().max() < 1.0e-10
    return w, p


def fingerprint(*fields):
    return sha256(
        b"".join(v.contiguous().numpy().tobytes() for v in fields)
    ).hexdigest()


def compact(data, core, init, seen, rule):
    mass, p = init
    batch = len(p)
    live = torch.ones_like(mass, dtype=torch.bool)
    p = p.flatten(0, 1)
    left = p.sum(2)[:, None] * p.new_tensor(arena.base.MASS)[None, :, None, None]
    right = arena.norm(p, 2)
    tape = []
    rows = []
    hashes = []
    for t, confirmed in enumerate(seen.unbind(1)):
        idx, hyp = live.nonzero(as_tuple=True)
        rows.append(len(idx))
        # Both likelihoods use the same incoming state. Only the actual joint observation moves it.
        basic = arena.state.compact_step(left, right, data[7][idx, t])[2]
        left, right, joint, ans = arena.step(data, t, idx, core, left, right, False)
        assert basic.min() > 0 and (joint <= basic + EPS).all()
        ratio = joint / basic
        assert (ratio <= 1 + EPS).all()
        base = torch.zeros_like(mass)
        base[idx, hyp] = mass[idx, hyp] * basic
        before = normalize(base)
        update = torch.zeros_like(mass)
        update[idx, hyp] = before[idx, hyp] * ratio
        after = normalize(update)
        panel = ans.new_zeros(batch, 6, 4)
        panel[idx, hyp] = ans
        result = (after[..., None] * panel).sum(1)
        mass = after.clone()
        if confirmed.any():
            mass[confirmed] = rule.select(before[confirmed], after[confirmed])
            assert (mass >= 0).all() and (mass.sum(1) - 1).abs().max() < 1.0e-10
        keep = mass[idx, hyp] > 0
        left, right = left[keep], right[keep]
        live = mass > 0
        assert len(left) == int(live.sum())
        hashes.append(fingerprint(left, right, mass, live, result))
        tape.append((result, before, after, mass))
    return tuple(torch.stack(col, 1) for col in zip(*tape, strict=True)), hashes, rows


def direct(data, core, init):
    w, p = init
    sample = [p.flatten(0, 1)] + [
        v.repeat_interleave(6, 0) if j in (1, 3, 4, 5, 7) else None
        for j, v in enumerate(data[1:], 1)
    ]
    panel, joint, basic = full.explicit(sample, core)
    panel = panel.reshape(len(w), 6, 20, 4).transpose(1, 2)
    j = joint.reshape(len(w), 6, 20).transpose(1, 2)
    b = basic.reshape(len(w), 6, 20).transpose(1, 2)
    assert b.min() > 0 and j.min() > 0 and (j / b).max() < 1 + EPS
    return panel, j, b


def project(initial, panel, joint, basic, seen, rule):
    w = initial
    tape = []
    for t, flag in enumerate(seen.unbind(1)):
        before = normalize(w * basic[:, t])
        after = normalize(w * joint[:, t])
        assert error(after, normalize(before * (joint[:, t] / basic[:, t]))) < 1.0e-10
        out = (panel[:, t] * after[..., None]).sum(1)
        w = after.clone()
        if flag.any():
            w[flag] = rule.select(before[flag], after[flag])
        tape.append((out, before, after, w))
    return tuple(torch.stack(c, 1) for c in zip(*tape, strict=True))


def read(when, fullmix, panel, joint, q):
    # Counterfactual readout of the retained components without changing their transitions.
    out = []
    for t in range(20):
        q = torch.where((when < t)[:, None], normalize(q * joint[:, t]), q)
        out.append(
            torch.where(
                (when < t)[:, None], (q[..., None] * panel[:, t]).sum(1), fullmix[:, t]
            )
        )
    return torch.stack(out, 1)


def verify(data, core, init, seen, rule, errors):
    trace, hashes, rows = compact(data, core, init, seen, rule)
    panel, joint, basic = direct(data, core, init)
    ref = project(init[0], panel, joint, basic, seen, rule)
    errors.append(agree(trace[0], ref[0]))
    errors.extend(error(u, v) for u, v in zip(trace[1:], ref[1:], strict=True))
    for t in range(1, 21):
        short = arena.cut(data, torch.arange(len(seen)), t)
        short[7] = data[7][:, :t]
        cut, h, n = compact(short, core, init, seen[:, :t], rule)
        assert h == hashes[:t] and n == rows[:t]
        errors.append(agree(cut[0], trace[0][:, :t]))
        errors.extend(
            error(u, v[:, :t]) for u, v in zip(cut[1:], trace[1:], strict=True)
        )
    return trace, hashes, rows, panel, joint, basic, ref[0]


def assess(data, core, coef, records, calls, rule, pred, errors):
    # Strip hidden damage indicators and allow only the current event flag into the state machine.
    public = [r[0] for r in records]
    when = torch.tensor([c[0] for c in calls])
    idx = torch.arange(len(when))
    seen = torch.arange(20)[None, :] == when[:, None]
    assert torch.equal(data[3][~seen], data[7][~seen])
    init = prior(public, coef, True)
    trace, hashes, rows, panel, joint, basic, external = verify(
        data, core, init, seen, rule, errors
    )
    pred["memory"] = trace[0]
    pred["external"] = external
    before, after, selected = (v[idx, when] for v in trace[1:])
    controls = rule.controls(before, after)
    controls["output_only"] = selected
    for key, q in controls.items():
        pred[key] = read(when, trace[0], panel, joint, q)
    errors.append(agree(pred["memory"], pred["output_only"]))
    # Rebuild the entire six-way mixture independently of the branch pruning.
    paths = old.compact(data, core, init[0][:, None], init[1][:, None])
    errors.append(agree(pred["disabled"], paths[0][:, 0]))
    blank = (
        init[0].new_tensor(MASS).expand_as(init[0]),
        torch.full_like(init[1], 1 / 40),
    )
    pred["unlinked"] = compact(data, core, blank, seen, rule)[0][0]
    for v in pred.values():
        rank(v)
    # No hidden record labels are used until the preceding predictions have been fixed.
    true = torch.tensor(
        [list(MASK.tolist()).index(list(map(int, r[1]))) for r in records]
    )
    pred["oracle"] = read(when, trace[0], panel, joint, one(true, after))
    corrected = [flip(r[0], r[1]) for r in records]
    updated = prior(corrected, coef)
    repaired, rhash, _, _, _, _, _ = verify(data, core, updated, seen, rule, errors)
    pred["repair_memory"] = repaired[0]
    for source, ref, h in ((public, trace, hashes), (corrected, repaired, rhash)):
        again, restore, _ = compact(data, core, prior(source, coef), seen, rule)
        assert h == restore and all(
            torch.equal(a, b) for a, b in zip(again, ref, strict=True)
        )
    detail = {
        "initial": init[0].tolist(),
        "joint": joint.tolist(),
        "basic": basic.tolist(),
        "panel": panel.tolist(),
        "rows": rows,
        "picked": selected.tolist(),
        "before": before.tolist(),
        "after": after.tolist(),
        "truth": true.tolist(),
        "corrected": repaired[3][idx, when].tolist(),
    }
    return detail, [hashes, rhash]


def training(batch):
    x, _, y, witness = batch
    weights = {}
    journal = {}
    for name in ("shared", "short_fit"):

        def loss(v, key=name):
            pred = short_path(x, v) if key == "short_fit" else Shared().run(x, v)[0]
            return blocks.cost(pred, y).mean()

        weights[name], journal[name] = blocks.fit(blocks.init(60), loss)
    return weights, journal, witness


@torch.no_grad()
def study(seeds, design=None):
    if design is None:
        design = Decision()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    batch = examples(first, n, coef, core)
    params, journal, avg, fixed, training_error = train(
        first, n, core, coef, learned.Design(), batch
    )
    extra, diary, witness = training(batch)
    data, skip, sealed, records, calls, flags, paths, visits, gap = sample(
        first, n, coef, core
    )
    parts = archive(records, coef)
    errors = []
    (
        x,
        route,
        idx,
        _,
        _,
        _,
    ) = blocks.inspect_route(data, core, parts, params, errors)
    pred, _ = blocks.alternatives(data, core, parts, params, x, idx, avg, fixed, errors)
    pred["router"] = route
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    pred["calibrated"] = a.r.forward(
        data, models["calibrated"], torch.zeros(80, dtype=x.dtype), "memory", 1.0
    )
    pred["pooled"] = old.full.explicit(data, core)[0]
    basic, _ = blocks.stream(skip, core, parts)
    pred["skip"] = mix(basic, basic[..., 10])
    for i, (t, _, _, _, prob, answer, _) in enumerate(calls):
        errors.extend(
            [
                abs(float(x[i, t, 10]) - prob),
                agree(x.new_tensor(answer), pred["weighted"][i, t]),
            ]
        )
    assert torch.equal(skip[3], data[7])
    pred["shared"] = Shared().run(x, extra["shared"])[0]
    pred["short_fit"] = short_path(x, extra["short_fit"])
    details, states = assess(data, core, coef, records, calls, design, pred, errors)
    for value in pred.values():
        rank(value)
    assert max(errors) < 1.0e-10
    gold = targets(sealed, pred["memory"])
    return {
        "search": visits,
        "stream_error": gap,
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "checks": calls,
        "opportunities": paths,
        "flags": flags,
        "trust": x[..., 10].tolist(),
        "damage": [sum(bits) for _, bits, _ in records],
        "states": states,
        "errors": errors,
        "fit": coef.tolist(),
        "training": journal,
        "design": {
            "plan": design.name,
            "training": diary,
            "weights": {k: v.tolist() for k, v in extra.items()},
            "witness": witness,
        },
        "details": details,
        "params": {k: v.tolist() for k, v in params.items()},
        "common": {k: v.tolist() for k, v in models.items()},
        "fixed": fixed,
        "block_train": training_error,
        "mean": avg.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
