"""PUPIL. Independent calibration for whether to allow paid audits and corrections."""

import json
import sys

import rtm_repair_memodaydory_iris as r
import rtm_repair_memodaydory_shutter as sh
import torch
from rtm_repair_memodaydory_shutter import a, b, d, g, n, y


def estimates(model, freq, test=False):
    x, e = a.support(freq)
    base = y.apply(a.design(x, e, "quadratic"), n.tensor(model["base"]))
    inputs = a.inputs(g.network(model["seed"]), x, e)
    values = {"quadratic": base}
    for key in (*r.TRAIN, *(r.CONTROL if test else ())):
        w = n.tensor(model["weights"][key if key in r.TRAIN else "bounded"])
        values[key] = base + r.read(inputs, w, key) / 4
    if test:
        torch.testing.assert_close(
            values["stream"], values["bounded"], rtol=0, atol=1e-9
        )
    return {k: v.reshape(-1, 5, 4) for k, v in values.items()}


def net_gate(x, plan, target, w, kind):
    observed = d.score(plan, target, kind)[:, :, -1]
    gain = observed[:, None, 3:] - observed[:, :3, None]
    mass = w.sum(2)
    means = (gain * w).sum(2) / mass.clamp_min(1e-14)
    return r.cv.ridge(x, means.reshape(-1, 1), mass.flatten())


def mask(x, weight):
    return y.apply(x, weight).view(-1, 3) > d.COST + 1e-12


def options(gate):
    return {
        "never": torch.zeros_like(gate),
        "learned": gate,
        "always": torch.ones_like(gate),
    }


def lock(values):
    out = {}
    for key, score in values.items():
        allow = score["learned"] > score["never"] + 1e-12
        out[key] = {
            "allow": allow,
            "selected": score["learned" if allow else "never"],
            "values": score,
        }
    base = out["quadratic"]["selected"]
    for key, entry in out.items():
        entry["keep"] = key == "quadratic" or entry["selected"] > base + 1e-12
    return out


def sample(model, offset):
    freq, target, sign = a.observed(model["env"], model["seed"] + offset, True)
    return (
        freq,
        target[:, None, :].expand(-1, 5, -1),
        a.mass(sign).transpose(1, 2),
        estimates(model, freq),
    )


def calibrate(model):
    freq, target, mass, raw = sample(model, 0)
    second, truth, w, held = sample(model, 100000)
    prob = truth.new_full((len(truth),), 1 / len(truth))
    gates, selection = {}, {}
    for kind in b.REQUESTS:
        x = d.features(freq, raw["quadratic"], kind)
        z = d.features(second, held["quadratic"], kind)
        scores = {}
        gates[kind] = {}
        for key in r.ARMS:
            weight = net_gate(x, d.policy(raw[key], kind), target, mass, kind)
            gates[kind][key] = weight.tolist()
            controls = options(mask(z, weight))
            values = sh.evaluate(
                d.policy(held[key], kind), truth, w, kind, controls, prob
            )
            scores[key] = {k: v[4] for k, v in values.items()}
        selection[kind] = lock(scores)
    return {**model, "gates": gates, "selection": selection}


@torch.inference_mode()
def study(path):
    with open(path) as fp:
        return [calibrate(model) for model in json.load(fp)]


if __name__ == "__main__":
    a.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
