"""R4968. Keep a verified update only when two duration priors agree in sign."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_duration as duration
import rtm_carry_online_budget_fault_gate as gate
import torch

RULES = (
    "ignore",
    "always",
    "agree",
    "other",
    "correct",
    "correctAgree",
    "correctOther",
)
evaluate = gate.evaluate


def flags(pair, steps, flips):
    live = np.broadcast_to(
        np.arange(64) >= (steps[:, 5] + 2)[:, None, None], (256, 9, 64)
    )
    corrected = live & ((flips[..., None] & 32) != 0)
    a, b = pair[:, 1] - pair[:, 0]
    agree = ((a > 1e-12) & (b > 1e-12)) | ((a < -1e-12) & (b < -1e-12))
    assert not np.any(agree & ~live)
    result = np.stack(
        [
            np.zeros_like(live),
            live,
            live & agree,
            live & ~agree,
            corrected,
            corrected & agree,
            corrected & ~agree,
        ]
    )
    assert not (result & ~live).any()
    count, error = duration.factor.panel.prefix.audit(
        np.moveaxis(result.astype(float), 0, -1), steps, flips
    )
    assert count > 0 and error == 0
    return result, count


def panel(i, doc, *args):
    src = duration.path(i)
    with np.load(src) as z:
        assert int(z["run"]) == 4964 + i and str(z["registration"]) == duration.REG
        pred = duration.old.pred
        assert str(z["inputs"]) == pred.sha(pred.inputs.path(i))
        assert str(z["reader"]) == pred.sha(pred.output(i))
        assert float(z["error"]) < 1e-10 and max(z["prefix"]) < 1e-10
        values = z["values"]
    assert values.shape == (2, 2, 2, 256, 9, 64)
    assert np.isfinite(values).all()
    seen = []

    def choose(_state, steps, flips):
        t = len(seen)
        seen.append(t)
        pair = values[:, :, t]
        live = np.arange(64) >= (steps[:, 5] + 2)[:, None, None]
        for n, mode in enumerate(("one", "two")):
            np.testing.assert_allclose(
                np.where(live, doc[mode][t], 0), pair[0, n], atol=1e-10, rtol=0
            )
        return flags(pair, steps, flips)

    with patch.object(gate, "policies", choose):
        record = evaluate(i, doc, *args)
    assert seen == [0, 1]
    record["duration"] = pred.sha(src)
    return record


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    with patch.object(gate, "evaluate", panel):
        data = gate.report()
    data.update(run=4968, registration=duration.REG, rules=RULES)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
