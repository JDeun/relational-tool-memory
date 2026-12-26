"""SHUTTER. Integrate paid auditing policies under each unseen environment."""

import json
import sys

import rtm_repair_memodaydory_diopter as d
import rtm_repair_memodaydory_keystone as k
import torch
from rtm_repair_memodaydory_diopter import COST, a, b, g, n, y

FIELDS = ("H", "J", "probe", "audit", "net", "help", "harm", "missed", "change")
REFERENCE = ("full", "omitted", "known", "prior")


def posterior(v):
    # Combine D branches using likelihood of each signal, including exact audits.
    q = a.SIGNAL
    denominator = 1 + q[None] * v[:, 4:5]
    x = (v[:, None, :4] + q[None, :, None] * v[:, None, 5:]) / denominator.clamp_min(
        1e-14
    )[..., None]
    return x, a.mass(v[:, 4]).transpose(1, 2)


def weights(mass):
    p = mass.sum(2)
    return p, mass / p.clamp_min(1e-14)[:, :, None]


def utilities(plan, truth, mass, kind):
    # Given true D, report corruption is independent of the fresh natural tool.
    ev = d.score(plan, truth, kind)
    p, post = weights(mass)
    audited = post @ ev[:, 3:]
    without = ev[:, :3]
    return p, without, audited


def evaluate(plan, truth, mass, kind, choices, p):
    reports, direct, paid = utilities(plan, truth, mass, kind)
    w = p[:, None] * reports
    g.require(abs(float(w.sum()) - 1) < 1e-12, "normalizer")
    gain = paid[:, :, 3] - direct[:, :, 3] - COST
    changes = (mass * d.changed(plan)).sum(2)
    out = {}
    for name, gate in choices.items():
        score = (torch.where(gate[:, :, None], paid, direct) * w[:, :, None]).sum(
            (0, 1)
        )
        audits = float(w[gate].sum())
        score[-1] -= COST * (1 + audits)
        out[name] = [
            float(score[0]),
            float(score[1]),
            float(score[2]),
            audits,
            float(score[3]),
            float(w[gate & (gain > 1e-12)].sum()),
            float(w[gate & (gain < -1e-12)].sum()),
            float(w[(~gate) & (gain > 1e-12)].sum()),
            float((p[:, None] * changes)[gate].sum()),
        ]
    return out


def theory(freq, env):
    trial = y.GRID[3 * env : 3 * env + 3]
    prior = k.reference(b.sources(env)).mean(0).expand(len(freq), 9)
    return {
        "known": posterior(k.posterior(freq, trial)),
        "omitted": posterior(k.posterior(freq, b.sources(env))),
        "full": posterior(k.posterior(freq, y.GRID)),
        "prior": posterior(prior),
    }


def controls(model, freq, predictions, kind):
    x = d.features(freq, predictions["linear"], kind)
    choices = {}
    for key in a.ARMS:
        coeff = n.tensor(model["gates"][kind][key])
        choices[key] = d.decisions(*d.gate(x, coeff))
    for key in a.CONTROL:
        choices[key] = choices["serial"]
    return choices


def report(model, items):
    freq, p, base = n.distribution(model["env"], items)
    refs = theory(freq, model["env"])
    truth, mass = refs["known"]
    torch.testing.assert_close(truth[:, 1], base, rtol=0, atol=1e-12)
    estimates = d.estimates(model, freq, True)
    output = {}
    for kind in b.REQUESTS:
        gates = controls(model, freq, estimates, kind)
        scores = {}
        for key, (pred, prob) in refs.items():
            plan = d.policy(pred, kind)
            _, before, after = utilities(plan, pred, prob, kind)
            delta = after[:, :, 3] - before[:, :, 3]
            choices = d.decisions(delta, delta)
            scores[key] = evaluate(plan, truth, mass, kind, choices, p)
        plans = {key: d.policy(pred, kind) for key, pred in estimates.items()}
        for key in ("exact", "literal"):
            g.require(n.same(plans[key], plans["serial"]), "projected action")
        for key, plan in plans.items():
            scores[key] = evaluate(plan, truth, mass, kind, gates[key], p)
        best = scores["known"]["split"][4]
        g.require(
            all(v[4] < best + 1e-10 for row in scores.values() for v in row.values()),
            "upper bound",
        )
        output[kind] = scores
    return {
        "env": model["env"],
        "initial": model["initial"],
        "support": len(freq),
        "scores": output,
    }


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        models = json.load(fp)
    items = n.histories()
    return {"fields": FIELDS, "rows": [report(v, items) for v in models]}


if __name__ == "__main__":
    a.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
