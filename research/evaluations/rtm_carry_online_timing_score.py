"""R2121. Paired diagnostic on lagged restoration in the three development panels."""

import json
import sys

import numpy as np
import rtm_carry_online_timing as trial
import torch

score = trial.trial.prior.score
model = trial.model


def report(lock):
    assert model.sha(trial.PATH) == lock
    with np.load(trial.PATH) as f:
        doc = trial.prepare(str(f["source"]))
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(v, f[k])
    _, _, matched, y, phase, novel = score.prior.prev.source.direct.load()
    with np.load(trial.trace.old.PATH) as f:
        masks = score.masks(f, matched, phase, novel)
    masks["recovered"] = masks["returnedFault"] | masks["returnedRule"]
    masks["lag"] = masks["recovered"] & doc["lag"].reshape(3, 128, 64)
    masks["confirmed"] = masks["recovered"] & ~masks["lag"]
    with np.load(model.PATH) as f:
        mlp = f["forecast"][model.NAMES.index("mlp")]
    names = ("mlp", "A", "B", "C", "D")
    q = np.stack([mlp, *doc["forecast"]])
    loss = (q - y.reshape(384, 1, 64)) ** 2
    risk = np.einsum("ahpt,p->aht", loss, trial.trace.old.data.WEIGHT).reshape(
        5, 3, 128, 64
    )
    draws = score.prior.prev.paired.draws()
    rows = {}
    for i, j in [(1, 0), (2, 0), (3, 0), (4, 0), (2, 1), (3, 2), (4, 3)]:
        d = risk[j] - risk[i]
        rows[names[i] + "_vs_" + names[j]] = {
            k: score.prior.prev.paired.estimate(d, draws, masks[k])
            for k in ("all", "recovered", "lag", "confirmed", *score.PROTECT)
        }
    c = rows["C_vs_mlp"]["recovered"]
    return {
        "run": 2121,
        "source": lock,
        "gain": rows,
        "draws": len(draws),
        "lagRequests": int(masks["lag"].sum()),
        "lagHistories": int(masks["lag"].any(-1).sum()),
        "fallbackByPath": doc["fallback"].sum((0, 2)).tolist(),
        "brier": dict(zip(names, risk.mean((1, 2, 3)).tolist(), strict=True)),
        "timing": bool(rows["B_vs_A"]["lag"]["bounds"][0] > 0),
        "scope": bool(rows["C_vs_B"]["lag"]["bounds"][0] > 0),
        "sufficient": bool(c["mean"] >= 0.0005 and c["bounds"][0] > 0),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
