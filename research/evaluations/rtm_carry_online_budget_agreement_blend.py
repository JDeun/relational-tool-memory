"""R5294. Fit the mixing table on R5124 and evaluate on archived R5264 histories."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_direct_anchor as prior
import torch

from research.runtime.rtm_agreement_blend import AgreementTransfer, evidence, moments

REG = "39800a802eece3545834251a0c027eb6ef1732dc"
SOURCE = prior.f.ROOT / "rtm-autoresearch-5292-direct-anchor.json"
LOCK = "30cb9b3a8ae71164a8968dfcbd1cfd05c70ae5a8de7702951702643a5670c99a"
SEEDS = (529401, 529402)
risk = prior.risk
MIX = (0, 1, 2, 3, 4, 8)


def fit():
    assert prior.f.pred.sha(prior.anchor.BASE) == prior.anchor.LOCK
    ref = json.loads(prior.anchor.BASE.read_text())
    models = prior.anchor.restore(ref)
    data = risk.load(True)
    assert (
        data[-1] == ref["training"]
        and prior.f.pred.sha(risk.repair.run.PATH) == ref["reads"][0]
    )
    acc = np.zeros((2, 24))
    for _, t, _, doc, (y, _), reads, obs in risk.panels(True, data):
        ix, initial, current, shared, d, fixed = obs
        h, b, k = ix
        keys = evidence(shared, fixed)
        for seed in range(5):
            key = (1, seed, 1)
            rel = risk.relation(reads[(slice(None), *key)], initial, current)
            direct = risk.evaluate(
                models[key], np.column_stack((shared, rel)), doc["one"][t][ix], d
            )
            acc += moments(keys, direct, fixed, y[h, k], doc["prob"][t, h, b]) / 10
    return acc


class Transform:
    def __init__(self, model):
        self.model = model
        self.hashes = []

    def __call__(self, obs, pred):
        ix, _, _, shared, _, fixed = obs
        np.testing.assert_array_equal(pred[0, 7][ix], fixed)
        keys = torch.from_numpy(evidence(shared, fixed))
        h, b, k = ix
        z = pred.copy()
        for col in MIX:
            v = torch.from_numpy(pred[:, col, h, b, k])
            z[:, col, h, b, k] = self.model(keys, torch.from_numpy(fixed), v).numpy()
        assert z.min() >= -1e-12 and z.max() <= 1 + 1e-12
        self.hashes.append(prior.f.raw.digest(z))
        return z


def report():
    assert prior.f.pred.sha(SOURCE) == LOCK
    before = json.loads(SOURCE.read_text())
    stats = fit()
    model = AgreementTransfer(stats)
    rule = Transform(model)
    with patch.object(prior, "SEEDS", SEEDS):
        result = prior.report(transform=rule)
    assert result["predictions"] == before["predictions"] and len(rule.hashes) == 80
    for k, v in result["means"].items():
        np.testing.assert_array_equal(
            np.array(v)[:, 5:8], np.array(before["means"][k])[:, 5:8]
        )
    result.update(
        run=5294,
        registration=REG,
        source=LOCK,
        original=result["predictions"],
        predictions=rule.hashes,
        training=prior.anchor.LOCK,
        stats=stats.tolist(),
        rates=model.rates.tolist(),
        pooled=float(model.pooled),
    )
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
