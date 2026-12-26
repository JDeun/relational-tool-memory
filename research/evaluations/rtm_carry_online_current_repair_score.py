"""R2145. Separate filter repair from correction of the internal score."""

import json
import sys

import numpy as np
import rtm_carry_online_current_repair as trial
import torch

model = trial.model
previous = trial.pair.twin.prior.prefix.previous
REFERENCE = "01e18051af27c7c9fd00ccfea10ea8290aa7810cb4ffc6d88c6963048781046e"


def report(lock):
    assert model.sha(trial.PATH) == lock and model.sha(trial.pair.PATH) == REFERENCE
    with np.load(trial.PATH) as f:
        assert str(f["weights"]) == model.sha(trial.pair.WEIGHTS) == trial.WEIGHT
        assert (
            tuple(f["names"]) == trial.pair.base.FIT and tuple(f["arms"]) == trial.ARMS
        )
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        assert model.sha(trial.inputs.PATH) == str(f["source"])
        with np.load(trial.inputs.PATH) as g:
            steps = g["steps"]
            raw = f["scores"]
            q, mask = trial.restore(raw, g["q"], g["stats"], steps)
        np.testing.assert_array_equal(q, f["forecast"])
        np.testing.assert_array_equal(mask, f["after"])
    with np.load(trial.pair.PATH) as f:
        ref = f["forecast"][:3, :, 0]
        diff = float(abs(raw - f["scores"][:3, :, 0, :, ::-1]).max())
    assert q.shape == (3, 3, 384, 64)
    before = float(np.max(abs(q - q[:, :1]) * ~mask))
    restored = np.max(abs(q[:, 2] - ref) * mask, axis=(1, 2))
    ends = np.column_stack([steps[:, 1:], np.full(384, 64)])
    spans = np.maximum(0, ends - steps - 2)
    np.testing.assert_array_equal(spans.sum(1), mask.sum(1))
    _, _, _, y, _, _ = previous.score.prior.prev.source.direct.load()
    loss = (q - y.reshape(384, 64)) ** 2
    draws = previous.score.prior.prev.paired.draws()
    effects = {}
    for k, risks in zip(trial.pair.base.FIT, loss, strict=True):
        effects[k] = {}
        for j, ctrl in enumerate(trial.ARMS[:2]):
            d = risks[j] - risks[2]
            effects[k][ctrl] = previous.score.prior.prev.paired.estimate(
                d.reshape(3, 128, 64), draws, mask.reshape(3, 128, 64)
            )
    gates = {
        "restore": bool(restored.max() <= 1e-9 and before == 0),
        "repair": effects["internal"]["ignore"]["bounds"][0] > 0,
        "additional": effects["internal"]["filter"]["bounds"][0] > 0,
    }
    return {
        "run": 2145,
        "source": lock,
        "clean": REFERENCE,
        "beforeError": before,
        "maxRestoredError": restored.tolist(),
        "maxSwappedScoreError": diff,
        "eligibleWindows": int((spans > 0).sum()),
        "requests": int(mask.sum()),
        "histories": int(mask.any(1).sum()),
        "draws": len(draws),
        "gates": gates,
        "brier": loss[..., mask].mean(-1).tolist(),
        "gain": effects,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
