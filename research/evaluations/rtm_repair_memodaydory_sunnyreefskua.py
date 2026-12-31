"""Estimate the benefit of discounting each archive under omitted training wires."""

import json

import torch
from rtm_repair_memodaydory_cloudberryauk import crossed
from rtm_repair_memodaydory_hawthornbaykite import MASS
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
    prior,
    rank,
    short_path,
    targets,
    train,
    training,
)

SEEDS = range(388301001, 388301009)


import rtm_repair_memodaydory_snowfirwarbler as initial
from rtm_repair_memodaydory_snowfirwarbler import fit_selector


def design(w):
    u = w.new_tensor(MASS)
    return torch.stack(
        (
            torch.ones_like(w[:, 0]),
            2 * w[:, 0] - 1,
            4 * w[:, 1] - 1,
            0.5 * (w - u).abs().sum(1),
        ),
        1,
    )


def select(values):
    good = values >= values.amax(1, keepdim=True) - 1.0e-12
    return good.to(torch.int8).argmax(1, keepdim=True).to(values.dtype) / 16


class Robust(initial.Prior):
    name = "robust"

    def fit(self, loss, w):
        record = super().fit(loss, w)
        x = design(w)
        counts = w.new_tensor(self.lengths)[:, None]
        delta = loss[:, :1] - loss
        penalty = torch.diag(w.new_tensor([0.0, 1.0, 1.0, 1.0]))
        solutions = []
        blocks = len(w) // 8
        for j in [blocks, *range(blocks)]:
            keep = torch.arange(len(w)) // 8 != j
            if not keep.any():
                continue
            z = x[keep]
            lhs = z.T @ (z * counts[keep]) + penalty
            rhs = z.T @ delta[keep]
            theta = torch.linalg.solve(lhs, rhs)
            assert (lhs @ theta - rhs).abs().max() < 1.0e-10
            solutions.append(theta)
        self.solutions = torch.stack(solutions)
        record["fits"] = self.solutions.tolist()
        return record

    def options(self, w):
        gains = design(w) @ self.solutions
        folds = gains[1:] if len(gains) > 1 else gains
        return select(folds.amin(0)), select(gains[0])

    def rate(self, w):
        return self.options(w)[0]


def compare(data, core, coef, public, calls, policy, main, original):
    pred, details, restore = initial.compare(
        data, core, coef, public, calls, policy, main, original
    )
    if main:
        w, p = prior(public, coef)
        v = policy.other(w)
        seen = torch.arange(20)[None, :] == torch.tensor([c[0] for c in calls])[:, None]
        for name, value in (
            ("global_rate", initial.Prior.rate(policy, w)),
            ("full_fit", policy.options(w)[1]),
        ):
            column = (1 - value) * w + value * v
            trace, _, rows = compact(data, core, (column, p), seen, Projection())
            ref, _, n = compact(data, core, (column, p), seen, Projection(), True)
            assert rows == n == details["rows"]
            assert agree(trace[0], ref[0]) < 1.0e-10
            pred[name] = trace[0]
            details[name] = value.flatten().tolist()
    return pred, details, restore


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Robust()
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
