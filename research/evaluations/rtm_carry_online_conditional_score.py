"""R2100. Evaluate incremental content-dependent writes over the same MLP."""

import json
import sys

import numpy as np
import rtm_carry_online_conditional as study
import rtm_carry_online_scale_score as old
import torch

model = study.model
score = old.score


def validate(lock):
    assert model.sha(study.PATH) == lock and model.sha(old.REF) == old.PREVIOUS
    _, held, mu = study.prepare()
    with np.load(study.WEIGHTS) as w, np.load(study.PATH) as f:
        assert str(f["weights"]) == model.sha(study.WEIGHTS)
        assert (
            str(w["source"]) == study.bias.LOCK
            and str(w["base"]) == study.bias.scale.transfer.WEIGHTS
        )
        assert (
            tuple(f["names"]) == study.NAMES
            and str(w["prompt"]) == model.net.base.PROMPT
        )
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        np.testing.assert_array_equal(w["schedule"], model.order())
        np.testing.assert_allclose(w["mu"], mu, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        for k in model.FIT:
            assert w[k].size == (127 if k == "mlp" else 128) and np.isfinite(w[k]).all()
            assert w[k + "_loss"].shape == (256,) and np.isfinite(w[k + "_loss"]).all()
        avg = study.bias.means(torch.from_numpy(w["trainScores"]))[1]
        np.testing.assert_allclose(w["avg"], avg, rtol=0, atol=1e-12)
        scores = torch.from_numpy(f["scores"])
        assert (
            scores.shape == (6, 384, 9, 8)
            and scores.isfinite().all()
            and scores[5].abs().max() < 1e-10
        )
        p = f["forecast"]
        np.testing.assert_allclose(
            p, study.predictions(held, scores, avg), rtol=0, atol=1e-12
        )
    with np.load(model.inputs.old.PATH) as f:
        doc = {k: f[k] for k in f.files}
    model.inputs.old.verify(doc)
    for i, t in enumerate(doc["steps"]):
        for j, end in enumerate([*t, 64]):
            start = t[j - 1] if j else 0
            _, idx, inv = np.unique(
                doc["flips"][i] % (1 << j), return_index=True, return_inverse=True
            )
            a = p[:, i, :, start:end]
            np.testing.assert_allclose(a, a[:, idx][:, inv], rtol=0, atol=1e-10)
    return p, doc


def report(lock):
    p, doc = validate(lock)
    _, _, matched, y, phase, novel = score.prior.prev.source.direct.load()
    masks = score.masks(doc, matched, phase, novel)
    masks["recovered"] = masks["returnedRule"] | masks["returnedFault"]
    draws = score.prior.prev.paired.draws()
    loss = (p - y.reshape(1, 384, 1, 64)) ** 2
    risk = np.einsum("ahpt,p->aht", loss, study.bias.WEIGHT.numpy()).reshape(
        len(p), 3, 128, 64
    )
    result = old.summarize(risk, study.NAMES, masks, draws)
    ref = json.loads(old.REF.read_text())
    assert abs(result["brier"]["base"] - ref["brier"]["mlp"]) < 1e-12
    assert abs(result["brier"]["base"] - result["brier"]["relationOff"]) < 1e-12
    gain = result["gain"]
    result["gates"]["baseProtection"] = all(
        gain["base"][k]["mean"] >= 0 for k in ("change", "fault")
    )
    result["pass"] = all(result["gates"].values())
    return {
        "run": 2100,
        "source": lock,
        "requests": 24576,
        "draws": len(draws),
        "predictionMet": gain["average"]["recovered"]["mean"] > 0
        and not result["pass"],
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
