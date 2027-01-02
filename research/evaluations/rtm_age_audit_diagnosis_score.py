"""R1564. Evaluate inferred cause and tool forecasts on the exact same positions."""

import argparse

import numpy as np
import rtm_age_audit_diagnosis as trial
import torch

sc = trial.scoring
score = sc.prior.score
seal = trial.seal


def losses(mass, fault, p, ph, y):
    actual = np.eye(4)[np.minimum(ph, 3)]
    return {
        "four": ((mass - actual[:, :, None, :]) ** 2).sum(-1),
        "cause": (fault - (ph == 2)[..., None]) ** 2,
        "tool": (p - y[..., None]) ** 2,
    }


def panel(values, phase, t, draws):
    active = np.isin(phase, [1, 2])
    before = np.arange(64)[None, :] < t[:, None]
    masks = {
        "all": np.ones_like(active),
        "active": active,
        "before": before & active,
        "after": ~before & active,
    }

    def stats(d, mask):
        return {
            "clean": score.paired(d[..., 0], draws, mask),
            "uniform": score.paired(score.average(d), draws, mask),
        }

    out = {}
    for kind in ("early", "late"):
        name = kind + "_internal"
        controls = ["off", kind + "_conditional", kind + "_episode", kind + "_relation"]
        if kind == "early":
            controls.append("late_internal")
        out[kind] = {}
        for key in controls:
            out[kind][key] = {
                m: {
                    metric: stats(values[key][metric] - values[name][metric], mask)
                    for metric in values[key]
                    if metric != "cause" or m != "all"
                }
                for m, mask in masks.items()
            }
    return out


def run(lock):
    raw = sc.grader.read(trial.PATH, lock)
    assert (
        raw["run"] == 1563
        and raw["early"] == trial.EARLY
        and raw["late"] == trial.LATE
        and raw["states"] == trial.cause.STATES
    )
    (
        _,
        _,
        bits,
        y,
        ph,
        _,
    ) = score.load(trial.study.train.SOURCE)
    old = sc.grader.read(trial.cause.PATH, trial.LATE)
    new = sc.grader.read(trial.study.PATH, trial.EARLY)
    steps = np.asarray(
        sc.grader.read(trial.study.train.channel.PATH, trial.study.train.SOURCE)[
            "held"
        ]["steps"]
    )
    values = {}
    for name, item in raw["paths"].items():
        if name == "off":
            p = new["off"]
        else:
            kind, model = name.split("_", 1)
            p = (new if kind == "early" else old)["predictions"][model]
        mass = np.asarray(item["mass"])
        np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-10, rtol=0)
        fault = np.asarray(item["fault"])
        a = mass[..., 1:3].sum(-1)
        assert (fault[a == 0] == 0.5).all()
        np.testing.assert_allclose(fault * a, mass[..., 2], atol=1e-13, rtol=0)
        if name == "off":
            zero = score.orient(a, bits) == 0
        values[name] = {
            k: score.orient(v, bits)
            for k, v in losses(mass, fault, np.asarray(p), ph, y).items()
        }
    result = {}
    draws = score.old.draws()
    for name, sl in (("usual", slice(64)), ("shifted", slice(64, 128))):
        data = {k: {m: v[sl] for m, v in d.items()} for k, d in values.items()}
        active = np.isin(ph[sl], [1, 2])
        result[name] = {
            "zeroAll": zero[sl].sum((0, 1)).tolist(),
            "zeroActive": zero[sl][active].sum(0).tolist(),
            "vs": panel(data, ph[sl], steps[sl], draws),
        }
    return {"run": 1564, "newTargets": 0, "source": lock, "panels": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    torch.set_num_threads(1)
    seal.b.decoder.print_report(run(parser.parse_args().lock))
