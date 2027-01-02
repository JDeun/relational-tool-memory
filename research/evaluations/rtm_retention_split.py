"""R969. Separate the history used for cause attribution and conditional prediction."""

import numpy as np
import rtm_retention_trial as trial
import torch

plan, b, rep = trial.plan, trial.b, trial.rep
archive = trial.root / "rtm-autoresearch-969-joint.json.gz"


def combine(pair, mask):
    # Set bits replace on with off for cause mass, stable, rule and inspection respectively.
    off, on = pair
    mass0, mass1 = off.sum(-1), on.sum(-1)
    weight = mass0 if mask & 1 else mass1

    def conditional(x, m, fallback):
        return np.divide(x[..., 1], m, out=fallback.copy(), where=m > 0)

    prior = conditional(off, mass0, np.zeros_like(mass0))
    keep = conditional(on, mass1, prior)
    ignore = conditional(off, mass0, keep)
    replace = np.array([bool(mask & (2 << i)) for i in range(3)])
    return (weight * np.where(replace, ignore, keep)).sum(-1)


def prepare():
    assert not archive.exists()
    entries, key = trial.load()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    outputs = {}
    drift = 0.0
    for v in trial.versions:
        e = entries[str(v)]
        with rep.active(v):
            i = trial.versions.index(v) % 4
            halves = [
                plan.select.initial_states(weights, e, i, [flag] * 16, 1)
                for flag in (False, True)
            ]
            items = []
            for left, right, cell in zip(*halves, e["cells"], strict=True):
                sig0, off = plan.lane(*left)
                sig1, on = plan.lane(*right)
                s = e["data"]["groups"]["795"][len(items)]
                assert (
                    trial.trial.digest([sig0, sig1, s["meta"]["source"]])
                    == cell["history"]
                )
                pair = np.array([off, on])
                assert (
                    pair.shape == (2, 64, 3, 2)
                    and np.isfinite(pair).all()
                    and pair.min() >= 0
                )
                ref = np.array([combine(pair, 15), combine(pair, 0), on[:, 1].sum(1)])
                drift = max(drift, float(np.abs(ref - np.asarray(cell["p"])[:3]).max()))
                items.append(pair.tolist())
            outputs[str(v)] = items
        print(v, "verified", drift, flush=True)
    assert drift < 1e-10
    for v in trial.versions:
        if (v - 949) % 8 >= 4:
            continue
        left, right = entries[str(v)], entries[str(v + 4)]
        for j, (a, c) in enumerate(zip(left["cells"], right["cells"], strict=True)):
            cut = int(plan.paths.divergence(a, c).min())
            np.testing.assert_array_equal(
                np.array(outputs[str(v)][j])[:, :cut],
                np.array(outputs[str(v + 4)][j])[:, :cut],
            )
    data = {"run": 969, "source": key, "maxDrift": drift, "joint": outputs}
    b.fresh.write(archive, data)
    print(trial.trial.digest(data), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare()
