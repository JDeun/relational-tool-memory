"""R2097. Exploratory decomposition on the same R2091 tool outcomes."""

import json
import sys

import numpy as np
import rtm_carry_online_bias as study
import rtm_carry_online_scale_score as prior
import torch

model = study.model
score = prior.score


def report(lock):
    assert model.sha(study.FROZEN) == lock and model.sha(prior.REF) == prior.PREVIOUS
    with np.load(study.FROZEN) as f:
        doc = {k: f[k] for k in f.files}
    assert tuple(doc["names"]) == study.NAMES and str(doc["held"]) == study.BASE
    replay = study.prepare(str(doc["training"]))
    assert set(doc) == set(replay)
    for k, v in replay.items():
        np.testing.assert_array_equal(doc[k], v)
    _, _, matched, y, phase, novel = score.prior.prev.source.direct.load()
    with np.load(model.inputs.old.PATH) as f:
        masks = score.masks(f, matched, phase, novel)
    masks["recovered"] = masks["returnedRule"] | masks["returnedFault"]
    draws = score.prior.prev.paired.draws()
    loss = (doc["forecast"] - y.reshape(1, 384, 1, 64)) ** 2
    risk = np.einsum("ahpt,p->aht", loss, model.inputs.old.data.WEIGHT).reshape(
        len(loss), 3, 128, 64
    )
    contrasts = {}
    for j, k in enumerate(study.NAMES[1:], 1):
        contrasts[k] = {
            key: score.prior.prev.paired.estimate(risk[j] - risk[0], draws, masks[key])
            for key in ("all", "recovered", *score.PROTECT)
        }
    ref = json.loads(prior.REF.read_text())
    assert all(v == ref["gain"]["relationOff"][k] for k, v in contrasts["off"].items())
    denominator = contrasts["off"]["recovered"]["mean"]
    assert denominator > 0
    share = 1 - contrasts["meanOrdinal"]["recovered"]["mean"] / denominator
    support = all(contrasts[k]["recovered"]["bounds"][0] > 0 for k in study.MAIN)
    return {
        "run": 2097,
        "source": lock,
        "brier": dict(zip(study.NAMES, risk.mean((1, 2, 3)).tolist(), strict=True)),
        "gain": contrasts,
        "meanShare": share,
        "support": support,
        "predictionMet": share >= 0.5 and not support,
        "means": doc["means"].tolist(),
        "requests": 24576,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
