"""R2339–2341. Exhaustive output reassignment with frozen writes and causal weights."""

import itertools
import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_causes_score as score
import torch

fit, old, test = score.fit, score.old, score.test
trial = test.trial
LOCK = "fda587f6d7ed25ffc555f674f4a4e7890dfee3f5322b9eb57f3c497f47bf2b4d"
REF = "fecfb3fde4d38e218468e4cdec3dbf0173be5cef49d0bfa73d91a93735327c1a"
PERMS = list(itertools.permutations(range(4)))


def rank(risks):
    delta = risks - risks[0]
    before = int((delta < -1e-13).sum())
    tied = int((abs(delta) <= 1e-13).sum())
    return {
        "better": before,
        "rank": [1 + before, before + tied],
        "risks": risks.tolist(),
    }


def lag(weights):
    return np.concatenate([weights[..., :1, :], weights[..., :-1, :]], axis=-2)


def alternatives(p, mean, v, off):
    assert v.shape == p.shape
    raw = np.stack([(p * v[..., perm]).sum(-1) for perm in PERMS])
    assert raw.shape == (24, *off.shape)
    uniform = v.mean(-1)
    assert abs(uniform).max() < 1e-10
    np.testing.assert_allclose(raw.mean(0), uniform, atol=1e-12, rtol=0)
    # The four centered token effects analytically sum to zero. Avoid perturbing ties.
    fixed = np.stack([(mean * v).sum(-1), (lag(p) * v).sum(-1), np.zeros_like(uniform)])
    out = old.decisions(off + 2 * np.tanh(np.concatenate([raw, fixed])))
    np.testing.assert_array_equal(out[-1], old.decisions(off))
    return out


def profile(j, q, steps, flips, y, masks, draws):
    fp, chosen, audit = test.dev.select_all(q, steps, flips, dict(enumerate(j)))
    np.testing.assert_array_equal(np.stack(list(chosen.values())), j)
    # One realized lookup per path, including in the uniform random assignment.
    risk = np.stack(
        [
            np.einsum("hpt,p->ht", (v - y) ** 2, test.W).reshape(3, 128, 64)
            for v in fp.values()
        ]
    )
    controls = {
        "trainMean": risk[24],
        "previous": risk[25],
        "uniform": risk[26],
        "lottery": risk[:24].mean(0),
    }
    ranks = {ph: rank(risk[:24, masks[ph]].mean(-1)) for ph in test.dev.PHASES}
    diff = (j != j[0]) @ test.W
    changed = diff.mean(-1)
    rows = {}
    for i, (k, v) in enumerate(controls.items()):
        row = {
            ph: trial.compare(v - risk[0], masks[ph], draws) for ph in test.dev.PHASES
        }
        row["changed"] = float(changed[24 + i] if i < 3 else changed[:24].mean())
        rows[k] = row
    return {
        "rank": ranks,
        "effects": rows,
        "permChanged": changed[:24].tolist(),
        "pairs": min(a["pairs"] for a in audit.values()),
        "prefixError": max(a["error"] for a in audit.values()),
    }


def report(replay):
    source = fit.PATH.with_name("rtm-autoresearch-2338-causes.json")
    assert fit.model.sha(source) == REF
    brier = json.loads(source.read_text())["profiles"]["0.8B"]["brier"]
    steps, flips, _ = trial.verify(*replay)
    x, held, _, cut = fit.data.anchor.load(fit.data.SOURCE)
    train = fit.masses(x[..., :3, :, :]).numpy()
    mean = np.einsum("hptk,p->tk", train, test.W) / len(train)
    np.testing.assert_allclose(mean.sum(-1), 1, atol=1e-12, rtol=0)
    p = fit.masses(held[..., :3, :, :]).numpy()
    inputs = held[..., :3, :, :].numpy()
    assert fit.model.sha(fit.study.INPUT) == fit.study.SOURCE
    with np.load(fit.study.INPUT) as f:
        np.testing.assert_array_equal(inputs, f["x"])
    off = np.log((inputs[..., 0, 5] + 1e-5) / (cut + 1e-5))
    saved = score.validate(LOCK, inputs, off)
    review = trial.review
    y = review.previous.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    _, masks = review.previous.risks(replay[0][None])
    draws = review.paired.draws()
    records = {}
    with np.load(fit.PATH) as f:
        for k, v in zip(fit.READ, f["tokens"], strict=True):
            if k not in fit.FIT:
                continue
            j = alternatives(p, mean, v, off)
            np.testing.assert_array_equal(
                j[0], old.decisions(off + 2 * np.tanh(saved[k]))
            )
            result = profile(j, replay[1], steps, flips, y, masks, draws)
            assert abs(result["rank"]["all"]["risks"][0] - brier["causes_" + k]) < 1e-13
            records[k] = result
    return {
        "run": 2341,
        "source": LOCK,
        "reference": REF,
        "draws": len(draws),
        "permutations": PERMS,
        "trainMean": mean.tolist(),
        "profiles": records,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(trial.prior.replay())
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
