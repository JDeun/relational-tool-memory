"""R5282. Matched three-way cause intervention around a frozen risk anchor."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_paired_trust as risk
import torch

from research.runtime.rtm_paired_trust import PairedTrust

REG = "051d920e41aeff870b3b641f0fdd8726be1027ee"
f = risk.f
BASE = f.ROOT / "rtm-autoresearch-5280-paired-trust.json"
LOCK = "14d06ac8b6a511101d29eaf831091d053cee71cb04fa710346a1dac692cd33a9"
NAMES = ("internal", "anchor", "direct", "sham", "riskDirect", "first", "odds", "F")
SEEDS = (528201, 528202)


def restore(ref):
    out = {}
    for key in [None, *risk.keys()]:
        coeff = np.asarray(ref["weights"][str(key)])
        assert coeff.shape == (43 if key is None else 55,) and np.isfinite(coeff).all()
        model = PairedTrust(np.zeros((len(coeff), len(coeff))), np.zeros_like(coeff))
        model.load_state_dict({"coefficient": torch.from_numpy(coeff)})
        out[key] = model
    return out


def forecasts(stack, raw):
    anchor = np.stack([stack[3], stack[3]])
    adjusted = risk.residual.apply(anchor, raw)
    a = stack.copy()
    a[0], a[1], a[2], a[4] = adjusted[0, 0], stack[3], adjusted[0, 1], stack[1]
    return np.stack([np.concatenate([a[:3], u[None], a[4:]]) for u in adjusted[1:, 0]])


def score(y, one, two):
    # The two shams share everything except the assumed binding. Average losses.
    assert np.array_equal(two[0, :3], two[1, :3]) and np.array_equal(
        two[0, 4:], two[1, 4:]
    )
    return (y - one) ** 2 - ((y - two) ** 2).mean(axis=0)


def report():
    assert f.pred.sha(BASE) == LOCK
    ref = json.loads(BASE.read_text())
    models = restore(ref)
    source = risk.load(False)
    assert ref["test"] == source[-1] and ref["reads"][1] == f.pred.sha(
        risk.transfer.QWEN
    )
    rows = [{} for _ in range(4)]
    jack = np.empty((4, 2, 128, 2, 2, 7))
    hashes = []
    for i, t, name, doc, (y, masks), reads, obs in risk.panels(False, source):
        if t == 0:
            prob, _ = f.inputs(i, doc)
            values = f.duration.verify(i)
            weights = f.coefficients(i)
        one = doc["one"][t]
        w = doc["prob"][t]
        gain = np.zeros((2, len(NAMES), *one.shape))
        iterator = risk.predictions(models, one, reads, obs)
        for j in range(2):
            for seed, (odds, raw) in enumerate(
                risk.residual.proposals(doc, t, prob[t], values, weights, reads, j)
            ):
                a, k, stack = next(iterator)
                assert (a, k) == (j, seed)
                assert f.raw.digest(stack) == ref["predictions"][len(hashes)]
                np.testing.assert_allclose(stack[6], odds[0], atol=1e-14, rtol=0)
                pair = forecasts(stack, raw)
                hashes.append(f.raw.digest(pair))
                gain[j] += score(y[:, None], one, pair) / 5
            assert seed == 4
        assert next(iterator, None) is None and not gain[:, 5].any()
        for e, env in enumerate(risk.ENVS):
            sl = slice(128 * e, 128 * (e + 1))
            total = (gain[:, :, sl] * w[sl, :, None]).sum(-2)
            for part, mask in masks.items():
                key = f"{env}/{name}/{part}"
                rows[i][key] = total[:, :, mask[sl]].mean(-1)
            for h in range(0, 128, 32):
                block = slice(128 * e + h, 128 * e + h + 32)
                v = gain[:, :, block].mean(-1)
                diff = (v[:, :1] - v[:, 1:]).reshape(14, 32, 9)
                err = doc["error"][t, block]
                s = risk.inc.s.score
                pseudo = s.joint.group(err, diff, w[block]).T
                np.testing.assert_allclose(
                    pseudo, s.checks.pairs(err, diff), atol=2e-14, rtol=0
                )
                jack[i, e, h : h + 32, t] = pseudo.reshape(32, 2, 7)
        print("replayed", i, t, file=sys.stderr, flush=True)
    assert len(hashes) == 80
    avg = {k: np.mean([row[k] for row in rows], axis=0) for k in rows[0]}
    for k, v in avg.items():
        np.testing.assert_allclose(
            v[:, [1, 4]], np.array(ref["means"][k])[:, [3, 1]], atol=1e-14, rtol=0
        )
    with patch.multiple(risk, NAMES=NAMES, SEEDS=SEEDS):
        results = risk.summarize(avg, jack, source[3])
    return {
        "run": 5282,
        "registration": REG,
        "exploratory": True,
        "source": LOCK,
        "methods": NAMES,
        "predictions": hashes,
        "draws": risk.DRAWS,
        "seeds": SEEDS,
        "means": {k: v.tolist() for k, v in avg.items()},
        "jack": jack.tolist(),
        **results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
