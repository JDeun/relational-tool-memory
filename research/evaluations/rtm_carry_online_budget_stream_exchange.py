"""R5353. Exchange routing decisions among tools within each matched replay."""

import json

import numpy as np
import rtm_carry_online_budget_stream_gate as gate
import torch

REG = "336a7e8cb67e3ca847ddc59574411960d30dad85"
LOCK = "adc4b63438e53f17b838bb0499de9d3290710e63fa0335869a8afe1a76bde0b5"
f = gate.f


def rotate(prob):
    if prob.ndim != 3 or prob.shape[0] != 8 or not np.isfinite(prob).all():
        raise ValueError("Expected two groups of four tools")
    own = (prob >= 0.5).reshape(2, 4, *prob.shape[1:])
    other = np.stack([np.roll(own, i, axis=1) for i in (1, 2, 3)])
    for moved in other:
        np.testing.assert_array_equal(moved.sum(1), own.sum(1))
    np.testing.assert_array_equal(
        other.sum(0) + own, np.broadcast_to(own.sum(1, keepdims=True), own.shape)
    )
    return other.reshape(3, *prob.shape)


class Study(gate.Study):
    @staticmethod
    def route(i, t, doc):
        h, b, w, p = gate.routing_inputs(i, t, doc)
        result = gate.compress(h, b, w, p)
        switched = gate.compress(h, b, w, rotate(p[0]))
        np.testing.assert_array_equal(result[0], switched[0])
        # Each method is a linear sum of per-path losses, not averaged predictions.
        result[1] = switched[1:].mean(0)
        return result


def report(path=f.ROOT / "rtm-autoresearch-5352-stream-gate.json"):
    assert f.pred.sha(path) == LOCK
    study, ref, test, src = gate.run_study(
        Study, f.ROOT / "rtm-autoresearch-5351-stream-outcomes.json"
    )
    blocks, windows, err = gate.check(study, src)
    old = json.loads(path.read_text())
    assert old["test"] == test and old["hashes"] == study.reader.hashes
    assert tuple(old["methods"]) == gate.NAMES and old["registration"] == gate.REG
    scores = {}
    for key, block in blocks.items():
        usage = study.usage[key].reshape(4, 4, 3).sum(1)
        np.testing.assert_allclose(
            usage,
            np.array(old["usage"][key]).reshape(4, 4, 3).sum(1),
            rtol=0,
            atol=1e-14,
        )
        delta = np.array(old["blocks"][key]) - block
        diff = np.array(old["gains"][key]) - windows[key]
        err = max(
            err, float(abs(delta[..., 10:]).max()), float(abs(diff[..., 10:]).max())
        )
        scores[key] = delta[..., :4].reshape(4, 4, 2, 2, 4).mean(1)
    assert err < 1e-12
    paired = np.stack(list(scores.values()))
    avg = paired.mean(1)
    positive = (avg > 1e-12).sum((0, 1, 2))
    advantage = avg[..., 0] - avg[..., 3]
    assert advantage.size == 16
    return {
        "run": 5353,
        "registration": REG,
        "source": LOCK,
        "exploratory": True,
        "test": test,
        "hashes": study.reader.hashes,
        "methods": gate.NAMES,
        "arms": ref["arms"],
        "rates": gate.base.RATES,
        "usage": {k: v.tolist() for k, v in study.usage.items()},
        "blocks": blocks,
        "gains": windows,
        "error": err,
        "pairedMethods": gate.NAMES[:4],
        "paired": {k: v.tolist() for k, v in scores.items()},
        "positive": positive.tolist(),
        "aboveOff": int((advantage > 1e-12).sum()),
        "signal": bool(positive[0] == 16 and (advantage > 1e-12).all()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
