"""Replicate the prior retention control on new histories with a locked threshold."""

import json
from hashlib import sha256

import numpy as np
import rtm_repair_memodaydory_silverforestauk as switch
import rtm_repair_memodaydory_tealhavenlark as old
import torch
from rtm_repair_memodaydory_tealhavenlark import (
    a,
    agree,
    archive,
    blocks,
    cut,
    error,
    learned,
    mix,
    rank,
    sample,
    targets,
)

cause = switch.previous
SEEDS = range(368101001, 368101009)


def fingerprints(fields):
    return [
        sha256(
            b"".join(v[:, t].contiguous().numpy().tobytes() for v in fields)
        ).hexdigest()
        for t in range(20)
    ]


def average(parts):
    x, y, odds = parts
    mass = odds.sigmoid()[:, None, None, None]
    return mass * x + (1 - mass) * y


class Watch(switch.Pick):
    def __init__(self, kind):
        super().__init__(kind)
        self.ledger = []

    def choose(self, s, m, old):
        self.ledger.append((s, m))
        return super().choose(s, m, old)


def compare(data, core, p, ids, kind, errors, verify=False):
    one, two = Watch(kind), Watch(kind)
    z = cause.run(data, core, p, ids, select=one)
    ref = cause.run(data, core, p, ids, dense=True, select=two)
    cause.match(z, ref, errors)
    assert len(one.ledger) == len(two.ledger) == 20
    for u, v in zip(one.ledger, two.ledger, strict=True):
        errors.extend(error(j, k) for j, k in zip(u, v, strict=True))
    if verify:
        for t in range(1, 21):
            portion = cut(data, torch.arange(len(p)), t)
            partial = cause.run(portion, core, p, ids, t, select=switch.Pick(kind))
            cause.match(partial, [v[:, :t] for v in z], errors)
    return z, ref[0], torch.stack([u[0] for u in one.ledger], 1)


def six_paths(data, core, records, coef, errors):
    functions = [
        old.full.Filter(ar, coef, "memory", False, False) for ar, _, _ in records
    ]
    w = torch.from_numpy(np.stack([f.w for f in functions]))[:, None]
    p = torch.from_numpy(
        np.stack([[old.full.marginal(row) for row in f.b] for f in functions])
    )[:, None]
    compact = old.compact(data, core, w, p)
    check = old.external(data, core, w, p)
    errors.extend(
        [
            agree(compact[0], check[0]),
            error(compact[1], check[1]),
            error(compact[2], check[2]),
        ]
    )
    return compact[0][:, 0]


class Retention(cause.Cause):
    def fit(self, first, n, coef, core, params, fixed):
        self.details = {}
        return super().fit(first, n, coef, core)

    def initial(self, p):
        return torch.full((len(p),), self.best, dtype=torch.long)

    def score(self, data, core, parts, x, pred, errors):
        p = average(parts)
        errors.append(error(p, data[0]))
        ids = self.initial(p)
        z, pred["external"], scores = compare(data, core, p, ids, "stick", errors, True)
        pred["memory"] = z[0]
        choices = cause.panel(data, core, p, errors)
        pred.update({"cause_" + str(i): u for i, u in enumerate(choices.unbind(1))})
        pred["trained"] = choices[:, self.best]
        pred["unlinked"] = compare(
            data, core, torch.full_like(p, 1.0 / 40), ids, "stick", errors
        )[0][0]
        self.details.update(picks=z[4].tolist(), scores=scores.tolist())
        for kind in ("main", "heaviest", "global_cause", "anti", "worst_start"):
            number = ids if kind != "worst_start" else torch.full_like(ids, self.worst)
            result = compare(
                data,
                core,
                p,
                number,
                "stick" if kind == "worst_start" else kind,
                errors,
            )[0]
            pred[kind] = result[0]
            self.details[kind] = result[4].tolist()
        for k in ("memory", "main", "trained", "worst_start", "anti"):
            errors.append(agree(pred[k][:, :2], pred["pooled"][:, :2]))
        return z

    def repair(self, data, core, parts, pred, errors):
        p = average(parts)
        fixed, ref, scores = compare(
            data, core, p, self.initial(p), "stick", errors, True
        )
        pred["repair_memory"] = fixed[0]
        errors.append(agree(fixed[0], ref))
        self.details.update(corrected=fixed[4].tolist(), fixed_scores=scores.tolist())
        return fixed

    def replay(self, data, core, parts):
        p = average(parts)
        return cause.run(data, core, p, self.initial(p), select=switch.Pick("stick"))


@torch.no_grad()
def study(seeds, design=None):
    if design is None:
        design = Retention()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    params, journal, avg, fixed, training_error = learned.train(
        first, n, core, coef, learned.Design()
    )
    training = design.fit(first, n, coef, core, params, fixed)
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
    if isinstance(design, Retention):
        pred["six"] = six_paths(data, core, records, coef, errors)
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
    # The writing policy sees only public histories. The correction uses the same requests.
    before = design.score(data, core, parts, x, pred, errors)
    repaired = archive(records, coef, True)
    after = design.repair(data, core, repaired, pred, errors)
    for flag, expected in ((False, before), (True, after)):
        again = archive(records, coef, flag)
        replay = design.replay(data, core, again)
        assert all(torch.equal(u, v) for u, v in zip(expected, replay, strict=True))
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
        "states": [fingerprints(z) for z in (before, after)],
        "errors": errors,
        "fit": coef.tolist(),
        "training": journal,
        "design": training,
        "details": design.details,
        "params": {k: v.tolist() for k, v in params.items()},
        "common": {k: v.tolist() for k, v in models.items()},
        "fixed": fixed,
        "block_train": training_error,
        "mean": avg.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
