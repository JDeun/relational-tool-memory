"""R8945. Check actual decisions, equivalence and early exits before grading."""

import numpy as np
import rtm_repair_memodaybudgetexit_data as data
from rtm_repair_memodaythin_policy import _array, _close


def verify_paths(ep, raw, width):
    shape = (5, 64, 4)
    np.testing.assert_array_equal(raw["order"], ep["order"])
    p = np.where(ep["choice"], ep["weight"], 1.0 - ep["weight"])
    prob = _array(raw, "probability", shape)
    _close(prob, p[None, :, None], "chosen direction")
    np.testing.assert_array_equal(
        prob > 0.5, np.broadcast_to(ep["choice"][None, :, None], shape)
    )
    state = _array(raw, "stateBytes", shape, "iu")
    slots = np.array([0, 1, 0, 1, 1])[:, None, None] * width * 4 * 4
    np.testing.assert_array_equal(state, np.broadcast_to(slots, shape))
    tokens = _array(raw, "tokens", shape, "iu")
    np.testing.assert_array_equal(
        tokens[:4], np.broadcast_to(tokens[0], tokens[:4].shape)
    )
    if np.any(tokens[4] < 2 * tokens[0]) or np.any(tokens <= 0):
        raise ValueError("Expected two padded rows on the conditional path")
    mid = _array(raw, "mid", shape)
    if np.any(mid[[0, 1, 4]]):
        raise ValueError("Unexpected adaptive readout")
    _close(mid[2], mid[3], "midpoint scores")
    early = _array(raw, "early", shape, "biu")
    expected = (np.maximum(prob, 1 - prob) >= 0.70) & (np.abs(mid) >= 0.75)
    np.testing.assert_array_equal(early, expected)
    score = _array(raw, "score", shape)
    np.testing.assert_array_equal(score[expected], mid[expected])
    for k in (2, 3):
        mask = ~expected[k]
        _close(score[k, mask], score[k - 2, mask], "fallback scores")
    pred = (score > 0).astype(np.int64)
    np.testing.assert_array_equal(pred, _array(raw, "pred", shape, "biu"))
    np.testing.assert_array_equal(early[2], early[3])
    np.testing.assert_array_equal(pred[[0, 2]], pred[[1, 3]])
    return pred


def policy(ep, raw, prior, width):
    pred = verify_paths(ep, raw, width)
    matched = (pred[[0, 4]] == prior).sum((1, 2))
    if np.any(matched != 256):
        raise ValueError("Failed to reproduce the original decisions")
    return pred, matched


def report():
    from rtm_repair_memodayanchorread_data import read as original

    old = original(8931)
    obs, ep = data.read(8941), data.read(8942)
    rows = [
        policy(
            ep,
            data.read(8943 + m),
            old["pred"][m, [1, 3]],
            obs[name + "_coef"].shape[1],
        )
        for m, name in enumerate(data.MODELS)
    ]
    return {
        "run": 8945,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8931, 8941, 8942, 8943, 8944)],
        "layout": "Locked positive predictions by model, path, policy, request. Internal vs external directions, output equality, adaptive branches, single versus paired token and slot counts checked. Matches out of 256 with R8931 single direct and conditional.",
    }, {
        "pred": np.stack([r[0] for r in rows]),
        "matches": np.stack([r[1] for r in rows]),
    }


if __name__ == "__main__":
    data.io.save(data.file(8945, "policy"), *report())
