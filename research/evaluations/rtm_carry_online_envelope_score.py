"""R2118. Compare inaccessible phase information and target-aware bounds with MLP."""

import json
import sys

import numpy as np
import rtm_carry_online_envelope as trial
import torch

model = trial.model
score = trial.prior.score


def report(lock):
    assert model.sha(trial.PATH) == lock
    doc = trial.prepare()
    with np.load(trial.PATH) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    _, _, matched, y, phase, novel = score.prior.prev.source.direct.load()
    with np.load(model.inputs.old.PATH) as f:
        masks = score.masks(f, matched, phase, novel)
    masks["recovered"] = masks["returnedFault"] | masks["returnedRule"]
    y = y.reshape(384, 1, 64)
    with np.load(model.PATH) as f:
        mlp = f["forecast"][model.NAMES.index("mlp")]
    values = doc["forecast"]
    pred = np.stack(
        [
            mlp,
            *values[:3],
            np.where(y, values[4], values[3]),
            np.where(y, values[6], values[5]),
        ]
    )
    assert np.isin(y, [0, 1]).all()
    w = model.inputs.old.data.WEIGHT
    loss = (pred - y) ** 2
    assert (loss[-1] <= loss[:-1] + 1e-11).all()
    risk = np.einsum("ahpt,p->aht", loss, w).reshape(6, 3, 128, 64)
    draws = score.prior.prev.paired.draws()
    names = ("mlp", "phase", "up", "down", "common", "free")
    rows = {}
    for j, name in enumerate(names[1:], 1):
        d = risk[0] - risk[j]
        row = {
            k: score.prior.prev.paired.estimate(d, draws, masks[k])
            for k in ("all", "recovered", *score.PROTECT)
        }
        mask = masks["recovered"]
        row["byPanel"] = [
            float(diff[where].mean()) for diff, where in zip(d, mask, strict=True)
        ]
        rows[name] = row
    phase_gain = rows["phase"]["recovered"]
    return {
        "run": 2118,
        "source": lock,
        "brier": dict(zip(names, risk.mean((1, 2, 3)).tolist(), strict=True)),
        "phaseMet": phase_gain["mean"] >= 0.0005 and phase_gain["bounds"][0] > 0,
        "room": min(rows["free"]["byPanel"]) > 0.0005,
        "gain": rows,
        "requests": 24576,
        "draws": len(draws),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
