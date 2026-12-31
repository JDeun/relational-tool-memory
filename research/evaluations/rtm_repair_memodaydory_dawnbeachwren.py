"""Replay every legal pair schedule, with a causal decision to defer twice."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_cloudberryauk import (
    crossed,
)
from rtm_repair_memodaydory_sageharborwren import (
    ARMS,
    EPS,
    Conditional,
    Projection,
    Selector,
    Shared,
    a,
    acquire,
    agree,
    archive,
    blocks,
    counts,
    examples,
    forward,
    learned,
    mix,
    old,
    prior,
    rank,
    short_path,
    targets,
    train,
    training,
)

SEEDS = range(386301001, 386301009)


import rtm_repair_memodaydory_cloudsprucelark as experiment
from rtm_repair_memodaydory_heathbaypipit import fit_selector


def interpolate(forks, m):
    ratio = m / 0.6
    result = []
    for path in forks:
        projected = []
        for t, (evidence, p), (b, q) in path:
            left, right = evidence * (1 - ratio), b * ratio
            z = left + right
            r = [(left * v + right * w) / z for v, w in zip(p, q, strict=True)]
            projected.append([t, [evidence, p], [z, r]])
        result.append(projected)
    return result


class Relative(experiment.Optional):
    name = "relative"
    high = 0.6

    def fit_branches(self, events, forks, gold):
        super().fit_branches(events, forks, gold)
        self.small = experiment.Optional()
        self.small.fit_branches(events, interpolate(forks, 0.2), gold)
        self.absolute = experiment.Optional()
        self.absolute.high = self.high
        self.absolute.cut = self.cut[:]
        return self.cut

    def choose(self, fresh, used, prefer, z, d, h):
        estimate = self.cut[4] + sum(
            v * w for v, w in zip(self.features(z, d, h), self.cut[5:], strict=True)
        )
        return (estimate > self.cut[3] + EPS) & (fresh | ~used)


def compare(data, core, coef, public, calls, policy, main, original):
    pred, details, restore = experiment.compare(
        data, core, coef, public, calls, policy, main, original
    )
    if main:
        small, second, _ = experiment.compare(
            data, core, coef, public, calls, policy.small, True, original
        )
        details["small"] = second
        details["small_cuts"] = policy.small.cut
        for k in experiment.CHECK:
            pred["small_" + k] = small[k]
        when = torch.tensor([c[0] for c in calls])
        seen = torch.arange(20)[None, :] == when[:, None]
        init = prior(public, coef)
        p, _, cost, steps = experiment.run(
            data, core, init, seen, policy.absolute, "updated"
        )
        q, _, other, log = experiment.run(
            data, core, init, seen, policy.absolute, "updated", True
        )
        same = torch.arange(20)[None, :] <= when[:, None] + 1
        assert (
            agree(p, q) < 1.0e-10
            and agree(p[same], original[same]) < 1.0e-10
            and cost == other == details["rows"]
        )
        for a0, b0 in zip(steps, log, strict=True):
            assert np.max(np.abs(np.array(a0) - np.array(b0))) < 1.0e-10
        pred["absolute"] = p
        details["absolute"] = steps
    return pred, details, restore


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Relative()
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
