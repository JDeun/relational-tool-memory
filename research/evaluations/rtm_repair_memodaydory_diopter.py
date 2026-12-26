"""DIOPTER. Learn whether a paid audit can change the action, help or hurt."""

import json
import sys

import rtm_repair_memodaydory_aperture as a
import torch
from rtm_repair_memodaydory_aperture import b, cv, g, y
from rtm_repair_memodaydory_keystone import c, n

COST = 1 / 128
MODES = ("never", "always", "disagree", "single", "split")


def estimates(model, freq, controls=False):
    weights = {k: n.tensor(v) for k, v in model["weights"].items()}
    x, e = a.support(freq)
    data = a.inputs(g.network(model["seed"]), x, e)
    values = {
        key: y.apply(a.design(x, e, key), weights[key])
        for key in ("linear", "quadratic")
    }
    for key in (*a.TRAIN, *(a.CONTROL if controls else ())):
        coeff = weights[key if key in a.TRAIN else "serial"]
        values[key] = values["linear"] + a.prediction(data, coeff, key) / 4
    if controls:
        for key in ("literal", "exact"):
            torch.testing.assert_close(values["serial"], values[key], rtol=0, atol=1e-9)
    return {k: v.reshape(-1, 5, 4) for k, v in values.items()}


def policy(scores, kind):
    ans, act = c.policy(scores.flatten(0, 1), kind)
    return ans.view(-1, 5, 5), act.view(-1, 5)


def signature(plan):
    answers, actions = plan
    stop = actions == 0
    i = (2 * actions - 1).clamp_min(0)
    lo = answers.gather(2, i[:, :, None])
    hi = answers.gather(2, (i + (~stop).long())[:, :, None])
    return torch.cat([actions[:, :, None], lo, hi], 2)


def changed(plan):
    s = signature(plan)
    return (s[:, :3, None] != s[:, None, 3:]).any(-1)


def score(plan, truth, kind):
    # Compare actions sharing the same target distribution within a context.
    return c.expected(
        tuple(v.flatten(0, 1) for v in plan), c.scores(truth.flatten(0, 1), kind)
    ).view(len(truth), 5, 4)


def features(freq, linear, kind):
    # Only past counts, the two reports and predictions of a shared direct path.
    # ± branches refer to hypothetical (not observed) audit results.
    plan = policy(linear, kind)
    value = score(plan, linear, kind)[:, :, -1]
    base = freq[:, None, :].expand(-1, 3, -1) / 8
    u = a.SIGNAL[:3].expand(len(freq), 3)
    gaps = value[:, None, 3:] - value[:, :3, None]
    x = torch.cat(
        [
            base,
            u[..., None],
            u.abs()[..., None],
            base * u[..., None],
            linear[:, :3],
            linear[:, :3].abs(),
            gaps,
            gaps.abs(),
            changed(plan).double(),
        ],
        2,
    )
    return x.flatten(0, 1)


def heads(x, weights, diff, delta):
    # weights are masses of (earlier history, report, D), shape N x 3 x 2.
    weight = weights.sum(-1)
    safe = weight.clamp_min(1e-15)
    changed_mass = (weights * diff).sum(-1)
    chance = changed_mass / safe
    net = (weights * delta).sum(-1) / safe
    denom = changed_mass.clamp_min(1e-15)
    better = (weights * diff * delta.clamp_min(0)).sum(-1) / denom
    worse = (weights * diff * (-delta).clamp_min(0)).sum(-1) / denom
    torch.testing.assert_close(chance * (better - worse), net, atol=1e-11, rtol=0)
    main = cv.ridge(x, torch.stack([chance, net], -1).reshape(-1, 2), weight.flatten())
    cost = (
        cv.ridge(
            x, torch.stack([better, worse], -1).reshape(-1, 2), changed_mass.flatten()
        )
        if float(changed_mass.sum())
        else torch.zeros_like(main)
    )
    return torch.cat([main, cost], 1)


def gate(x, coeff):
    chance, single, gain, harm = y.apply(x, coeff).T
    split = chance.clamp(0, 1) * (gain.clamp_min(0) - harm.clamp_min(0))
    return split.reshape(-1, 3), single.reshape(-1, 3)


def decisions(split, single):
    no = torch.zeros_like(split, dtype=torch.bool)
    return {
        "never": no,
        "always": ~no,
        "disagree": (a.SIGNAL[:3] == 0).expand_as(no),
        "single": single > COST + 1e-12,
        "split": split > COST + 1e-12,
    }


def calibrate(model):
    freq, target, d = a.observed(model["env"], model["seed"], True)
    predictions = estimates(model, freq)
    weights = a.mass(d).transpose(1, 2)
    truth = target[:, None, :].expand(-1, 5, -1)
    params = {}
    for kind in b.REQUESTS:
        x = features(freq, predictions["linear"], kind)
        params[kind] = {}
        for key, z in predictions.items():
            plan = policy(z, kind)
            t = score(plan, truth, kind)[:, :, -1]
            delta = t[:, None, 3:] - t[:, :3, None]
            diff = changed(plan)
            coef = heads(x, weights, diff, delta)
            g.require(bool(coef.isfinite().all()), "calibration")
            params[kind][key] = coef.tolist()
    return {**model, "gates": params}


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        models = json.load(fp)
    return [calibrate(v) for v in models]


if __name__ == "__main__":
    a.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
