"""Revise archive weights before the first observation and measure prefix reach."""

import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_copperelmwren as previous
import torch
from rtm_repair_memodaydory_cloudberryauk import crossed
from rtm_repair_memodaydory_hawthornbaykite import MASS
from rtm_repair_memodaydory_hawthornbaykite import direct as six
from rtm_repair_memodaydory_laurelbanktern import flip
from rtm_repair_memodaydory_sageharborwren import (
    ARMS,
    Conditional,
    Projection,
    Selector,
    Shared,
    a,
    acquire,
    agree,
    archive,
    blocks,
    compact,
    counts,
    examples,
    forward,
    learned,
    mix,
    old,
    prefix,
    prior,
    rank,
    scores,
    short_path,
    targets,
    train,
    training,
)

SEEDS = range(388101001, 388101009)


def first_minimum(losses):
    return int((losses <= losses.min() + 1.0e-12).nonzero()[0, 0])


def endpoints(data, core, start, end, components, when):
    panel, joint, basic = six(data, core, (start, components))
    product = joint.cumprod(1)
    assert product.min() > 0 and basic.min() > 0
    values = []
    for weight in (start, end):
        mass = weight[:, None, :] * product
        den = mass.sum(2, keepdim=True)
        num = (mass[..., None] * panel).sum(2)
        assert den.min() > 0 and num.min() >= 0
        values.append(torch.cat((den, num), 2))
    samples = torch.stack(values, 2)
    prefix = [
        row[: t + 1].tolist() for row, t in zip(samples, when.tolist(), strict=True)
    ]
    return samples, prefix


def interpolate(samples, rate):
    a0, a1 = samples.unbind(2)
    mass = (1 - rate) * a0 + rate * a1
    return mass[..., 1:] / mass[..., :1]


def checked(p, q):
    gap = float((p - q).abs().max())
    assert gap < 1.0e-10 and torch.equal(rank(p), rank(q))
    return gap


class Prior:
    name = "prior"

    def other(self, w):
        return w.new_tensor(MASS).expand_as(w)

    def fit(self, loss, w):
        rates = loss.sum(0) / loss.new_tensor(self.lengths).sum()
        self.index = first_minimum(rates)
        leave = []
        for j in range(len(w) // 8):
            ix = (torch.arange(len(w)) // 8) != j
            if ix.any():
                leave.append(
                    first_minimum(
                        loss[ix].sum(0) / loss.new_tensor(self.lengths)[ix].sum()
                    )
                )
        return {"index": self.index, "leave": leave, "objective": rates.tolist()}

    def rate(self, w):
        return w.new_full((len(w), 1), self.index / 16)

    def inputs(self, w):
        v = self.other(w)
        rate = self.rate(w)
        assert v.min() > 0 and abs(v.sum(1) - 1).max() < 1.0e-10
        joint = (1 - rate) * w + rate * v
        assert joint.min() > 0 and abs(joint.sum(1) - 1).max() < 1.0e-10
        return v, rate, joint


def grid(data, core, init, policy, checks, original):
    w, p = init
    v = policy.other(w)
    when = torch.tensor([v[0] for v in checks])
    samples, pack = endpoints(data, core, w, v, p, when)
    keep = torch.arange(20)[None, :] <= when[:, None]
    candidates = torch.stack([interpolate(samples, j / 16) for j in range(17)], 2)
    checked(candidates[:, :, 0][keep], original[keep])
    lengths = (when + 1).tolist()
    policy.lengths = lengths

    def fit(gold):
        labels = torch.nn.functional.one_hot(gold.long(), 4).to(candidates.dtype)
        sums = (
            (candidates - labels[:, :, None]).square().sum(3) * keep[:, :, None]
        ).sum(1)
        config = policy.fit(sums, w)
        return dict(
            w=w.tolist(), v=v.tolist(), loss=sums.tolist(), prefix=pack, **config
        )

    return fit


def fit_selector(first, n, coef, core, clock, selector, policy):
    groups, sealed, records, locked, signals, paths, _, _ = previous.acquire(
        first + 40000, n, coef, core, clock
    )
    fixed = [prefix(p, e) for p, e in zip(paths, signals, strict=True)]
    x = np.array([f for _, f in fixed])
    init = prior([r[0] for r in records], coef)
    pred = []
    cost = []
    ordered = ("reference", "cell", "time", "memory")
    for key in ordered:
        data = groups[key]
        checks = locked[key]
        seen = (
            torch.arange(20)[None, :] == torch.tensor([c[0] for c in checks])[:, None]
        )
        small, _, rows = compact(data, core, init, seen, Projection())
        dense, _, other = compact(data, core, init, seen, Projection(), True)
        assert rows == other and agree(small[0], dense[0]) < 1.0e-10
        direct = blocks.b.forward(data, core, "full", 0)
        rank(direct)
        if key == "reference":
            train_prior = grid(data, core, init, policy, checks, small[0])

        pred.append((small[0], direct))
        cost.append(sum(rows))
    # Gold is opened once, after all four pairs of training predictions are frozen.
    gold = targets(sealed, pred[0][0])
    calibration = train_prior(gold)
    hit = scores(pred, gold)
    fitted = selector.fit(x, hit)
    return {
        "rule": policy.name,
        "calibration": calibration,
        "name": selector.name,
        "features": fixed,
        "paths": paths,
        "signals": signals,
        "checks": [locked[k] for k in ordered],
        "gold": gold.tolist(),
        "predictions": [[p.tolist() for p in pair] for pair in pred],
        "hit": hit.tolist(),
        "weights": fitted,
        "rows": cost,
    }


def compare(data, core, coef, public, calls, policy, main, original):
    when = torch.tensor([c[0] for c in calls])
    seen = torch.arange(20)[None, :] == when[:, None]
    keep = torch.arange(20)[None, :] <= when[:, None]
    ix = torch.arange(len(when))
    w, p = prior(public, coef)
    v, rate, chosen = policy.inputs(w)

    def reader(weight, components=p, dense=False):
        return compact(data, core, (weight, components), seen, Projection(), dense)

    trace, hashes, rows = reader(chosen)
    dense, _, other = reader(chosen, p, True)
    assert rows == other and sum(rows) == 20 * len(calls) + 5 * sum(
        c[0] + 1 for c in calls
    )
    errors = [checked(x, y) for x, y in zip(trace, dense, strict=True)]
    pred = {"updated": trace[0], "updated_external": dense[0]}
    # Direct single-state reader uses the identical reweighted initial state.
    pooled = list(data)
    pooled[0] = (chosen[:, :, None, None, None] * p).sum(1)
    pred["matched"] = blocks.b.forward(pooled, core, "full", 0)
    pred["separate"] = old.compact(data, core, chosen[:, None], p[:, None])[0][:, 0]
    errors.append(checked(trace[0][keep], pred["separate"][keep]))
    errors.append(checked(trace[0][:, 0], pred["matched"][:, 0]))
    details = {
        "w": w.tolist(),
        "v": v.tolist(),
        "rate": rate.flatten().tolist(),
        "chosen": chosen.tolist(),
        "states": hashes,
        "rows": rows,
    }
    if main:
        samples, pack = endpoints(data, core, w, v, p, when)
        details["prefix"] = pack
        p_end = reader(v)[0][0]
        pred.update(endpoint=p_end, inverted=reader(w.flip(1))[0][0])
        for amount, actual in (
            (0.0, original),
            (1.0, p_end),
            (rate[:, None], trace[0]),
        ):
            errors.append(checked(interpolate(samples, amount)[keep], actual[keep]))
        errors.append(checked(interpolate(samples, rate[:, None]), pred["separate"]))
        details["before"] = trace[1][ix, when].tolist()
        details["after"] = trace[2][ix, when].tolist()
        for t in range(1, 21):
            sub = arena.cut(data, ix, t)
            sub[7] = data[7][:, :t]
            q, h, n = compact(sub, core, (chosen, p), seen[:, :t], Projection())
            assert h == hashes[:t] and rows[:t] == n
            for i, x in enumerate(q):
                assert torch.equal(x, trace[i][:, :t])
    details["gap"] = max(errors)

    def restore(records):
        def rebuild(raw, large=False):
            mass, components = prior(raw, coef)
            return reader(policy.inputs(mass)[2], components, large)

        corrected = [flip(r[0], r[1]) for r in records]
        answers, h, cost = rebuild(corrected)
        alt, _, count = rebuild(corrected, True)
        assert rows == cost == count
        for x, y in zip(answers, alt, strict=True):
            checked(x, y)
        for raw, target, sig in ((public, trace, hashes), (corrected, answers, h)):
            q, states, n = rebuild(raw)
            assert states == sig and n == rows
            for x, y in zip(target, q, strict=True):
                assert torch.equal(x, y)
        details["corrected"] = h
        return answers[0]

    return pred, details, restore


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Prior()
    changes = {}
    selector = Selector()
    design = Projection()
    clock = Conditional()

    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    batch, certificate = examples(first, n, coef, core, clock)
    params, journal, avg, fixed, training_error = train(
        first, n, core, coef, learned.Design(), batch
    )
    extra, diary, witness = training(batch)
    fit = fit_selector(first, n, coef, core, clock, selector, policy)
    groups, sealed, records, locked, signals, paths, options, reader, picked = acquire(
        first, n, coef, core, clock, selector
    )
    parts = archive(records, coef)
    skip = groups["skip"]
    frozen = {}
    mixed = {}
    for key in ARMS:
        data, calls = groups[key], locked[key]
        errors = []
        (
            x,
            route,
            idx,
            _,
            _,
            _,
        ) = blocks.inspect_route(data, core, parts, params, errors)
        pred, _ = blocks.alternatives(
            data, core, parts, params, x, idx, avg, fixed, errors
        )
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

        public = [r[0] for r in records]
        assert max(errors) < 1.0e-10
        if key in ("time", "cell", "plan", "self_direct"):
            mixed[key] = crossed(data, core, coef, public, calls, pred)
            v, changes[key], _ = compare(
                data,
                core,
                coef,
                public,
                calls,
                policy,
                False,
                torch.tensor(mixed[key]["predictions"]["memory"], dtype=x.dtype),
            )
            mixed[key]["predictions"].update({k: p.tolist() for k, p in v.items()})
            continue
        action = forward(
            data, core, coef, public, calls, design, pred, errors, options[key]
        )
        v, changes[key], redo = compare(
            data, core, coef, public, calls, policy, key == "memory", pred["memory"]
        )
        pred.update(v)
        if key == "memory":
            recover = redo
            online = torch.stack(reader.trace, 1)
            assert torch.equal(online, pred["memory"])
            pred["memory"] = online
        assert max(errors) < 1.0e-10
        frozen[key] = pred, calls, errors, action, x[..., 10].tolist()
    frozen["memory"][0]["repair_updated"] = recover(records)
    result = {}
    for key, (pred, calls, errors, action, trust) in frozen.items():
        details, states = action(records)
        for value in pred.values():
            rank(value)
        assert max(errors) < 1.0e-10
        result[key] = details, states
    gold = targets(sealed, frozen["reference"][0]["memory"])
    reports = {}
    for key, (pred, calls, errors, _, trust) in frozen.items():
        details, states = result[key]
        reports[key] = {
            "search": counts(calls),
            "stream_error": max(errors),
            "gold": gold.tolist(),
            "predictions": {k: v.tolist() for k, v in pred.items()},
            "checks": calls,
            "options": options[key],
            "trust": trust,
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

    z = reports["memory"]
    z["reference"] = reports["reference"]
    assert reader.states == z["states"][0] and reader.rows == z["details"]["rows"]
    z.update(
        update=changes,
        method=policy.name,
        selector=fit,
        chosen=picked,
        crossed=mixed,
        clock=certificate,
        signals=signals,
        paths=paths,
        online={"rows": reader.rows, "hashes": reader.states},
    )
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
