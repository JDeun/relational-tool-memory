"""Prefer disagreement cases without observing either expert at test-time routing."""

import json

import rtm_repair_memodaydory_maplebrooktern as base
import torch
from rtm_repair_memodaydory_maplebrooktern import (
    a,
    agree,
    archive,
    b,
    choose,
    collect,
    cost,
    dispatch,
    expert,
    fit,
    gate,
    init,
    inspect_route,
    masked,
    mix,
    rank,
    residual,
    stream,
    targets,
    train_data,
)

SEEDS = range(356301001, 356301009)


class Design(base.Design):
    def terms(self, x, y, l, r):
        left, right = rank(l), rank(r)
        dist = 0.75 * mix(x, x[..., 10]) + 0.25 * y
        margin = dist.gather(-1, left[..., None]) - dist.gather(-1, right[..., None])
        target = margin.squeeze(-1) + 0.25 * (cost(r, dist) - cost(l, dist))
        scale = 1.0 + 7.0 * (left != right).to(target.dtype)
        return target, scale

    def loss(self, score, x, y, l, r):
        target, scale = self.terms(x, y, l, r)
        return ((score - target).square() * scale).sum() / scale.sum()


def train(first, n, core, coef, design):
    a0, y0 = train_data(first + 80000, n, core, coef)
    params = {}
    stats = {}

    def learn(k, length, fn):
        params[k], stats[k] = fit(init(length), fn)
        return params[k]

    net = learn(
        "blocks",
        80,
        lambda v: 0.5 * sum(cost(expert(a0, v, h), y0).mean() for h in (0, 1)),
    )
    x, y = train_data(first + 90000, n, core, coef)
    avg = x[..., 8:13].mean((0, 1))
    blind = masked(x, avg)
    l, r = expert(x, net, 0), expert(x, net, 1)
    fixed = int(cost(r, y).mean() < cost(l, y).mean() - 1.0e-12)
    learn("memory", 60, lambda w: design.loss(gate(x, w), x, y, l, r))
    learn("blind", 60, lambda w: design.loss(gate(blind, w), x, y, l, r))
    learn("previous", 60, lambda w: base.Design().loss(gate(x, w), x, y, l, r))
    learn("direct", 60, lambda w: cost(mix(x, gate(x, w).sigmoid()), y).mean())
    learn(
        "both",
        60,
        lambda w: cost(mix(torch.cat((l, r), -1), gate(x, w).sigmoid()), y).mean(),
    )
    for kind in ("adapter", "output"):
        learn(
            kind,
            60,
            lambda w, k=kind: cost(expert(x, net, fixed, residual(x, w), k), y).mean(),
        )
    return params, stats, avg, fixed, [float(cost(z, y).mean()) for z in (l, r)]


@torch.no_grad()
def study(seeds, design=None):
    if design is None:
        design = Design()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    params, journal, avg, fixed, training_error = train(first, n, core, coef, design)
    data, sealed, records = collect(first, n, coef)
    parts = archive(records, coef)
    errors = []
    x, y, idx, ext, hashes, counts = inspect_route(data, core, parts, params, errors)
    pred, paths = base.alternatives(
        data, core, parts, params, x, idx, avg, fixed, errors
    )
    paths["previous"] = choose(x, params["previous"])
    pred["previous"] = dispatch(x, params["blocks"], paths["previous"])[0]
    pred.update(memory=y, external=ext)
    paths["memory"] = idx
    errors.extend(
        [
            agree(y, pred["mask_held"]),
            agree(y, torch.where(idx[..., None] == 0, pred["left"], pred["right"])),
        ]
    )
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    pred["calibrated"] = a.r.forward(
        data, models["calibrated"], torch.zeros(80, dtype=y.dtype), "memory", 1.0
    )
    corrected = archive(records, coef, True)
    fresh, repair, choice, _, fixed_hashes, _ = inspect_route(
        data, core, corrected, params, errors
    )
    paths["repair"] = choice
    pred["repair"] = repair
    pred["repair_direct"] = mix(fresh, fresh[..., 10])
    pred["repair_held"] = dispatch(fresh, params["blocks"], idx)[0]
    pred["repair_choice"] = dispatch(x, params["blocks"], choice)[0]
    for tag, old, seen, route, signatures in (
        (False, y, x, idx, hashes),
        (True, repair, fresh, choice, fixed_hashes),
    ):
        again, tape = stream(data, core, archive(records, coef, tag))
        key = choose(again, params["memory"])
        assert torch.equal(key, route) and torch.equal(seen, again)
        assert torch.equal(dispatch(again, params["blocks"], key)[0], old)
        assert signatures == [b.fingerprint(list(v)) for v in tape]
    for v in pred.values():
        rank(v)
    assert max(errors) < 1.0e-10
    gold = targets(sealed, y)
    return {
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "routes": {k: v.tolist() for k, v in paths.items()},
        "counts": counts,
        "fixed": fixed,
        "block_train": training_error,
        "mean": avg.tolist(),
        "errors": errors,
        "states": [hashes, fixed_hashes],
        "fit": coef.tolist(),
        "trust": x[..., 10].tolist(),
        "prior": parts[2].sigmoid().tolist(),
        "restored": fresh[..., 10].tolist(),
        "damage": [sum(bits) for _, bits, _ in records],
        "mass": [z for _, _, z in records],
        "training": journal,
        "params": {k: v.tolist() for k, v in params.items()},
        "common": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
