"""R2094. One primary transfer test with three preselected diagnostic variants."""

import json
import sys

import numpy as np
import rtm_carry_online_scale as study
import torch

score = study.prior.score
model = study.model
PREVIOUS = "1447029fdc7804551029fd3989332478dcf373ca90b0c63af6b8e2a1fb58c69d"
REF = study.PATH.with_name("rtm-autoresearch-2091-adapter.json")


def summarize(risk, names, masks, draws):
    assert len(risk) == len(names)
    gains = {}
    for k, c in zip(names[1:], risk[1:], strict=True):
        delta = c - risk[0]
        effects = {
            key: score.prior.prev.paired.estimate(delta, draws, masks[key])
            for key in ("all", "recovered", *score.PROTECT)
        }
        effects["panels"] = delta.mean((1, 2)).tolist()
        gains[k] = effects
    gates = study.prior.gates(gains)
    return {
        "brier": dict(zip(names, risk.mean((1, 2, 3)).tolist(), strict=True)),
        "gain": gains,
        "gates": gates,
        "pass": all(gates.values()),
    }


def report(lock):
    assert model.sha(study.PATH) == lock and model.sha(REF) == PREVIOUS
    with np.load(study.PATH) as f:
        verified = study.prepare(str(f["source"]))
        assert set(verified) == set(f.files)
        for k, v in verified.items():
            np.testing.assert_array_equal(f[k], v)
    _, _, matched, y, phase, novel = score.prior.prev.source.direct.load()
    with np.load(model.inputs.old.PATH) as f:
        masks = score.masks(f, matched, phase, novel)
    masks["recovered"] = masks["returnedRule"] | masks["returnedFault"]
    draws = score.prior.prev.paired.draws()
    rows = {}
    controls = []
    for k, p in zip(study.VARIANTS, verified["forecast"], strict=True):
        loss = (p - y.reshape(1, 384, 1, 64)) ** 2
        risk = np.einsum("ahpt,p->aht", loss, model.inputs.old.data.WEIGHT).reshape(
            len(p), 3, 128, 64
        )
        names = model.NAMES
        if k == "large4":
            risk = np.concatenate([risk, np.stack(controls)])
            names = study.NAMES
        else:
            controls.append(risk[0])
        rows[k] = summarize(risk, names, masks, draws)
    reference = json.loads(REF.read_text())
    for k, v in rows["small1"].items():
        assert v == reference[k]
    large = rows["large4"]
    gains = large["gain"]
    return {
        "run": 2094,
        "source": lock,
        "rows": rows,
        "pass": large["pass"],
        "predictionMet": gains["large1"]["recovered"]["mean"]
        > 0
        > gains["mlp"]["recovered"]["mean"],
        "transfer": all(
            rows["large1"]["gain"][k]["recovered"]["bounds"][0] > 0
            for k in ("relationOff", "latest")
        ),
        "requests": 24576,
        "draws": len(draws),
        "primary": "large4",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
