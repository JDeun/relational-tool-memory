"""R1097. One hypothetical channel-health observation with retained evidence."""

import numpy as np
import rtm_age_fault_sensor as prior
import torch

trial = prior.score.trial
study = trial.study
b, root, digest = trial.b, trial.root, trial.digest
PATH = root / "rtm-autoresearch-1097-branches.json.gz"
EPS = 1e-40


def branch(args, t, positive):
    first, old, rows, ledger, h = args
    obs, base, point, reported = rows[t]
    data = list(rows)
    # The observation term also occurs in the fault path. Cancel its scale there.
    left, right = (EPS, 1.0) if positive else (1.0, 0.0)
    data[t] = (obs * left, base * (right / left), point, reported)
    values = [
        study.full.single((first, old, data, ledger, h), omit=j)
        for j in (None, *sorted(ledger))
    ]
    p, log = map(np.stack, zip(*values, strict=True))
    rate = study.full.RATE
    initial = np.r_[1 - len(ledger) * rate, np.full(len(ledger), rate)]
    peak = log.max(0)
    w = initial[:, None] * np.exp(log - peak)
    total = w.sum(0)
    return (p * w).sum(0) / total, peak + np.log(total)


def paths(args, t):
    no, log0 = branch(args, t, False)
    yes, log1 = branch(args, t, True)
    # Recover the exact positive-path mass by subtracting the EPS leakage.
    scale = np.maximum(log0, log1)
    a = np.exp(log0 - scale)
    c = np.exp(log1 - scale) - a * EPS
    u = no * a
    v = yes * np.exp(log1 - scale) - u * EPS
    assert (a[t:] > 0).all() and (c[t:] > 0).all()
    z = np.stack((u, v, a, c), -1) / (a + c)[:, None]
    z[:t] = np.stack([no[:t], np.zeros(t), np.ones(t), np.zeros(t)], -1)
    np.testing.assert_array_equal(no[:t], yes[:t])
    return z


def prepare():
    ref, _, _, plans, _ = trial.prev.load()
    idx = plans["immediate"][0].argmax(1)
    steps = plans["immediate"][1][np.arange(len(idx)), idx]
    raw = []
    for j, (_, args) in enumerate(study.full.cases(range(20))):
        t = steps[j]
        z = paths(args, t)
        np.testing.assert_allclose(z[:, :2].sum(-1), ref[j], atol=1e-10, rtol=0)
        check = np.empty((64, 2, 2, 2))
        study.compact(args, joint_out=check)
        mass = check[t].sum(0)
        expected = np.r_[mass[:, 1], mass.sum(1)]
        np.testing.assert_allclose(z[t], expected, atol=1e-10, rtol=0)
        for error in prior.RATES:
            p, _, _ = prior.sensor(z, np.zeros(64, bool), error)
            np.testing.assert_allclose(
                p[:, :t], np.broadcast_to(ref[j, :t], (2, t)), rtol=0, atol=1e-10
            )
            current, _, _ = prior.sensor(expected[None], np.zeros(1, bool), error)
            np.testing.assert_allclose(p[:, t], current[:, 0], rtol=0, atol=1e-10)
            if error == 0.5:
                np.testing.assert_allclose(
                    p, np.broadcast_to(ref[j], p.shape), rtol=0, atol=1e-10
                )
        raw.append(z)
        if (j + 1) % 32 == 0:
            print(j + 1, flush=True)
    return {
        "run": 1097,
        "source": trial.prev.LOCK,
        "steps": steps.tolist(),
        "paths": np.stack(raw).tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
