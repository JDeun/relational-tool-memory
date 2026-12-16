"""R969. Paired effect of moving an individual record at four separate decisions."""

from itertools import permutations

import numpy as np
import rtm_retention_split as split
import torch

trial, b = split.trial, split.b
score = trial.score
NAMES = ("causeMass", "stable", "rule", "fault")


def attribution(losses):
    parts = np.zeros((4, *losses.shape[1:]))
    for order in permutations(range(4)):
        mask = 0
        for j in order:
            new = mask | (1 << j)
            parts[j] += (losses[mask] - losses[new]) / 24
            mask = new
    drift = float(abs(parts.sum(0) - (losses[0] - losses[15])).max())
    assert drift < 1e-12
    return parts, drift


def evaluate(pair, phase, y, reference):
    probabilities = np.stack([split.combine(pair, i) for i in range(16)])
    assert -1e-12 <= probabilities.min() <= probabilities.max() <= 1 + 1e-12
    for k, i in ((0, 1), (15, 0)):
        np.testing.assert_allclose(
            probabilities[k], reference[..., i, :], atol=1e-10, rtol=0
        )
    losses = (probabilities - y) ** 2
    soft = (reference[..., 3, :] - y) ** 2
    parts, drift = attribution(losses)
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )

    def describe(gain):
        return score.contrasts(gain, phase, indices)

    by_mask = {str(i): describe(losses[0] - losses[i]) for i in range(16)}
    parts_by_name = {k: describe(part) for k, part in zip(NAMES, parts, strict=True)}
    vs_soft = describe(soft - losses[4])
    vs_off = describe(losses[15] - losses[4])
    main = by_mask["4"]
    passed = all(
        score.uniform(g["all"]) and g["all"]["gain"] >= 0.0005 for g in (main, vs_soft)
    )
    passed = (
        passed
        and main["rule"]["bounds"][0] > 0
        and all(main[k]["gain"] >= 0 for k in ("fault", "ruleReturn", "faultReturn"))
    )
    return {
        "bits": list(NAMES),
        "candidate": 4,
        "pass": passed,
        "maxDrift": drift,
        "vsIgnore": vs_off,
        "vsSoft": vs_soft,
        "vsApply": by_mask,
        "attribution": parts_by_name,
    }


def load_data():
    doc = b.fresh.read(split.archive)
    entries, key = trial.load()
    assert key == doc["source"] and doc["run"] == 969
    assert trial.trial.digest(doc) == DIGEST
    rows = []
    for v in trial.versions:
        if (v - 949) % 8 >= 4:
            continue
        pair = []
        for j in (v, v + 4):
            entry = entries[str(j)]
            flags = entry["matched"]
            reference = np.array([c["p"] for c in entry["cells"]])[flags]
            joint = np.asarray(doc["joint"][str(j)])[flags]
            labels = trial.decode(j, entry, key, b.fresh.read(trial.target(j)))
            pair.append(
                (
                    joint,
                    trial.plan.phases(j, entry)[flags],
                    np.asarray(labels)[flags],
                    reference,
                )
            )
        rows.append([np.stack(x, axis=1) for x in zip(*pair, strict=True)])

    def values(i):
        x = np.stack([row[i] for row in rows])
        return x.reshape(2, 4, *x.shape[1:])

    joint, phase, y, reference = map(values, range(4))
    assert joint.shape == (2, 4, 8, 2, 2, 64, 3, 2) and phase.shape == y.shape == (
        2,
        4,
        8,
        2,
        64,
    )
    return key, (np.moveaxis(joint, 4, 0), phase, y, reference)


def report():
    key, inputs = load_data()
    return {
        "run": 969,
        "commitment": key,
        "newTargets": 0,
        "inputs": DIGEST,
        **evaluate(*inputs),
    }


DIGEST = "5e1f3019f24bd699d88e419b9249a8cd3dfc8d395ef6dc18fc62ab16ab743d9b"

if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
