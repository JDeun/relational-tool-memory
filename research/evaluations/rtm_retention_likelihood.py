"""R971. Compare prequential observation likelihoods of two synchronized filters."""

import numpy as np
import rtm_retention_split_score as prior
import torch

split, b, trial = prior.split, prior.b, prior.trial
plan, rep = split.plan, split.rep
archive = trial.root / "rtm-autoresearch-971-likelihoods.json.gz"


def lane(initial, rows, ledger):
    model = plan.select.state(initial)
    joint, normalizers = [], []
    for t, row in enumerate(rows):
        joint.append(plan.credit.factor(model, *row, ledger.get(t)))
        normalizers.append(float(model.normalizer))
    assert np.isfinite(normalizers).all() and min(normalizers) > 0
    return torch.stack(joint).numpy(), normalizers


def prepare():
    assert not archive.exists()
    entries, key = trial.load()
    frozen = b.fresh.read(split.archive)
    assert trial.trial.digest(frozen) == prior.DIGEST and key == frozen["source"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    z = {}
    drift = 0.0
    for v in trial.versions:
        e = entries[str(v)]
        with rep.active(v):
            i = trial.versions.index(v) % 4
            halves = [
                plan.select.initial_states(weights, e, i, [flag] * 16, 1)
                for flag in (False, True)
            ]
            paths = []
            for left, right, ref in zip(*halves, frozen["joint"][str(v)], strict=True):
                a, off = lane(*left)
                c, on = lane(*right)
                drift = max(drift, float(abs(np.stack([a, c]) - np.asarray(ref)).max()))
                paths.append([off, on])
            z[str(v)] = paths
        print(v, drift, flush=True)
    assert drift < 1e-10
    for v in trial.versions:
        if (v - 949) % 8 >= 4:
            continue
        left, right = [entries[str(j)]["cells"] for j in (v, v + 4)]
        for j, (a, c) in enumerate(zip(left, right, strict=True)):
            cut = int(plan.paths.divergence(a, c).min())
            np.testing.assert_array_equal(
                np.asarray(z[str(v)][j])[:, :cut], np.asarray(z[str(v + 4)][j])[:, :cut]
            )
    doc = {"run": 971, "source": key, "joint": prior.DIGEST, "maxDrift": drift, "z": z}
    b.fresh.write(archive, doc)
    print(trial.trial.digest(doc), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare()
