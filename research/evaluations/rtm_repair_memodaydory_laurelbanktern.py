"""Merge verified hypotheses inside the next transition, preserving both marginals."""

import json

import rtm_repair_memodaydory_slateelmthrush as prev
import torch
from rtm_repair_memodaydory_hawthornbaykite import (
    EPS,
    MASK,
    MASS,
    Shared,
    a,
    agree,
    archive,
    arena,
    blocks,
    direct,
    error,
    examples,
    fingerprint,
    flip,
    learned,
    mix,
    normalize,
    old,
    one,
    prior,
    rank,
    read,
    sample,
    short_path,
    targets,
    train,
    training,
)

SEEDS = range(374501001, 374501009)


class Projection:
    name = "projection"

    def __init__(self, early=False):
        self.early = early

    def select(self, before, after):
        return before if self.early else after

    def controls(self, before, after):
        r = prev.Second()
        opts = r.controls(before, after)
        opts["pair_pre"] = opts.pop("pre")
        opts.update(pair_post=r.select(before, after), six_pre=before)
        return opts


def project_mixture(q, l, r, dense=False, audit=None):
    # The compressed route never forms the modes x wiring product.
    mass = l * q[:, :, None, None, None]
    if not dense:
        return mass.sum(1), arena.norm((mass.sum(2).unsqueeze(3) * r).sum(1), 2)
    p = (mass.unsqueeze(4) * r.unsqueeze(2)).sum(1)
    u = p.sum(3)
    v = arena.norm(p.sum(1), 2)
    if audit is not None:
        prob = u.unsqueeze(3) * v.unsqueeze(1)
        assert (
            error(prob.sum(1), p.sum(1)) < 1.0e-10
            and error(prob.sum(3), p.sum(3)) < 1.0e-10
        )
        assert (p.flatten(1).sum(1) - 1).abs().max() < 1.0e-10 and q.min() > 0
        tv = (p - prob).abs().flatten(1).sum(1) / 2
        kl = (
            (p * (p.clamp_min(1.0e-100).log() - prob.clamp_min(1.0e-100).log()))
            .flatten(1)
            .sum(1)
        )
        entropy = -(q * q.log()).sum(1)
        assert (2 * tv.square() <= kl + EPS).all() and (kl <= entropy + EPS).all()
        audit.extend(torch.stack((tv, kl, entropy), 1).tolist())
    return u, v


def compact(data, core, init, seen, rule, dense=False, audit=None):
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
        left, right, joint, ans = arena.step(data, t, idx, core, left, right, dense)
        assert basic.min() > 0 and (joint <= basic + EPS).all()
        ratio = joint / basic
        assert (ratio <= 1 + EPS).all()
        base = torch.zeros_like(mass)
        base[idx, hyp] = mass[idx, hyp] * basic
        before = normalize(base)
        update = torch.zeros_like(mass)
        update[idx, hyp] = mass[idx, hyp] * joint if dense else before[idx, hyp] * ratio
        after = normalize(update)
        panel = ans.new_zeros(batch, 6, 4)
        panel[idx, hyp] = ans
        result = (after[..., None] * panel).sum(1)
        mass = after.clone()
        chosen = mass.clone()
        if confirmed.any():
            q = rule.select(before[confirmed], after[confirmed])
            chosen[confirmed] = q
            take = confirmed[idx]
            assert torch.equal(hyp[take].view(-1, 6), torch.arange(6).expand(len(q), 6))
            u, v = project_mixture(
                q,
                left[take].unflatten(0, (-1, 6)),
                right[take].unflatten(0, (-1, 6)),
                dense,
                audit,
            )
            at = take & (hyp == 0)
            left[at], right[at] = u, v
            # This slot represents the whole projected mixture, not mask zero.
            mass[confirmed] = 0.0
            mass[confirmed, 0] = 1.0
        keep = mass[idx, hyp] > 0
        left, right = left[keep], right[keep]
        live = mass > 0
        assert len(left) == int(live.sum())
        hashes.append(fingerprint(left, right, mass, live, result))
        tape.append((result, before, after, chosen))
    return tuple(torch.stack(col, 1) for col in zip(*tape, strict=True)), hashes, rows


def verify(data, core, init, seen, rule, errors):
    trace, hashes, rows = compact(data, core, init, seen, rule)
    panel, joint, basic = direct(data, core, init)
    loss = []
    ref, _, counts = compact(data, core, init, seen, rule, True, loss)
    assert counts == rows and len(loss) == len(seen)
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
    return trace, hashes, rows, panel, joint, basic, ref[0], loss


def assess(data, core, coef, records, calls, rule, pred, errors):
    # Strip hidden damage indicators and allow only the current event flag into the state machine.
    public = [r[0] for r in records]
    when = torch.tensor([c[0] for c in calls])
    idx = torch.arange(len(when))
    seen = torch.arange(20)[None, :] == when[:, None]
    assert torch.equal(data[3][~seen], data[7][~seen])
    init = prior(public, coef, True)
    trace, hashes, rows, panel, joint, basic, external, loss = verify(
        data, core, init, seen, rule, errors
    )
    pred["memory"] = trace[0]
    pred["external"] = external
    before, after, selected = (v[idx, when] for v in trace[1:])
    controls = rule.controls(before, after)
    controls["output_only"] = selected
    for key, q in controls.items():
        pred[key] = read(when, trace[0], panel, joint, q)
    pre = Projection(True)
    pred["pre"] = compact(data, core, init, seen, pre)[0][0]
    errors.append(agree(pred["pre"], compact(data, core, init, seen, pre, True)[0][0]))
    for i, j in (("memory", "disabled"), ("pre", "six_pre")):
        errors.append(agree(pred[i][idx, when + 1], pred[j][idx, when + 1]))
    errors.append(agree(pred["disabled"], pred["output_only"]))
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
    repaired, rhash, _, _, _, _, _, _ = verify(data, core, updated, seen, rule, errors)
    pred["repair_memory"] = repaired[0]
    for source, ref, h in ((public, trace, hashes), (corrected, repaired, rhash)):
        again, restore, _ = compact(data, core, prior(source, coef), seen, rule)
        assert h == restore and all(
            torch.equal(a, b) for a, b in zip(again, ref, strict=True)
        )
    detail = {
        "projection": loss,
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


@torch.no_grad()
def study(seeds, design=None):
    if design is None:
        design = Projection()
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
