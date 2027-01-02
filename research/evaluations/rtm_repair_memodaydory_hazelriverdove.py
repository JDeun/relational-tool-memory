"""Give the learned controls and the recurrent reader the same verified examples."""

import json
from hashlib import sha256

import rtm_repair_memodaydory_wildmeadowauk as first_run
import torch
from rtm_repair_memodaydory_maplebrooktern import (
    cost,
    expert,
    fit,
    gate,
    init,
    masked,
    residual,
    train_data,
)
from rtm_repair_memodaydory_sandyelmauk import (
    a,
    agree,
    archive,
    blocks,
    fingerprints,
    learned,
    mix,
    old,
    rank,
    sample,
    targets,
)

SEEDS = range(370301001, 370301009)


def digest(x):
    return sha256(x.contiguous().numpy().tobytes()).hexdigest()


def examples(first, n, coef, core):
    data, skip, sealed, records, calls, _, _, visits, gap = sample(
        first + 90000, n, coef, core
    )
    parts = archive(records, coef)
    x = blocks.stream(data, core, parts)[0]
    basic = blocks.stream(skip, core, parts)[0]
    assert gap < 1.0e-10 and len(calls) == n * 8
    for i, (t, _, _, _, q, answer, _) in enumerate(calls):
        assert torch.equal(x[i, :t], basic[i, :t])
        assert abs(float(x[i, t, 10]) - q) < 1.0e-10
        assert agree(mix(x, x[..., 10])[i, t], x.new_tensor(answer)) < 1.0e-10
    y = torch.eye(4, dtype=x.dtype)[targets(sealed, mix(x, x[..., 10]))]
    record = {
        "selected": [v[:3] for v in calls],
        "visits": visits,
        "gap": gap,
        "observed": digest(x),
        "basic": digest(basic),
        "labels": digest(y),
    }
    return x, basic, y, record


def train(first, n, core, coef, design, batch):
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
    x, _, y, _ = batch
    avg = x[..., 8:13].mean((0, 1))
    blind = masked(x, avg)
    l, r = expert(x, net, 0), expert(x, net, 1)
    fixed = int(cost(r, y).mean() < cost(l, y).mean() - 1.0e-12)
    learn("memory", 60, lambda w: design.loss(gate(x, w), x, y, l, r))
    learn("blind", 60, lambda w: design.loss(gate(blind, w), x, y, l, r))
    learn("previous", 60, lambda w: blocks.Design().loss(gate(x, w), x, y, l, r))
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


class Verified(first_run.Feedback):
    name = "verified_feedback"
    modes = first_run.Feedback.modes + ("lift_fit",)

    def training(self, first, n, coef, core):
        x, _, y, _ = self.batch
        return x, y

    def predict(self, x, w, key="memory"):
        if key != "lift_fit":
            return super().predict(x, w, key)
        z, e, rate, out = self.inputs(x, w)
        h, r = first_run.sequential(z, e, rate)
        residual = z.tanh() @ out + first_run.previous(r)
        return (self.base(x).log() + residual).softmax(-1), h, r, x

    def fit(self, first, n, coef, core, params, fixed):
        log = super().fit(first, n, coef, core, params, fixed)
        _, basic, y, witness = self.batch
        self.basic, log["training"]["basic_fit"] = fit(
            init(60), lambda w: cost(self.predict(basic, w)[0], y).mean()
        )
        log["weights"]["basic_fit"] = self.basic.tolist()
        log["witness"] = witness
        del self.batch
        return log

    def score(self, data, core, parts, x, pred, errors):
        actual = super().score(data, core, parts, x, pred, errors)
        pred["basic_fit"] = self.predict(x, self.basic)[0]
        lifted = self.predict(x, self.w, "lift_fit")
        pred["lift"] = lifted[0]
        assert all(
            torch.equal(u, v) for u, v in zip(lifted[1:], actual[1:], strict=True)
        )
        errors.append(agree(lifted[0][:, 0], actual[0][:, 0]))
        return actual


@torch.no_grad()
def study(seeds, design=None):
    if design is None:
        design = Verified()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    design.batch = examples(first, n, coef, core)
    params, journal, avg, fixed, training_error = train(
        first, n, core, coef, learned.Design(), design.batch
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
