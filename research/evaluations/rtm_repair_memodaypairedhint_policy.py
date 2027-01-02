"""R8959. Verify question-specific corrections and interventions without labels."""

import numpy as np
import rtm_repair_memodaypairedhint_data as data
from rtm_repair_memodaythin_policy import _array, _close


def verify_memory(raw, obs, name):
    language = np.arange(64) % 2
    d = obs[name + "_coef"].shape[1]
    scores = []
    for stage, prefix in (("mid", "mid"), ("final", "")):
        key = name + "_" + prefix
        mean, scale, coef = [
            obs[key + (k.title() if prefix else k)][language].astype(np.float32)
            for k in ("mean", "scale", "coef")
        ]
        h = _array(raw, stage, (64, 2, d))
        z = (h - mean[:, None]) / scale[:, None]
        scores.append((z * coef[:, None]).sum(-1))
    mid, final = scores
    gate = _array(raw, "gate", (64,), "biu")
    np.testing.assert_array_equal(
        gate, (mid[:, 0] > mid[:, 1]) & (final[:, 0] > final[:, 1])
    )
    _close(_array(raw, "late", (64,)), final.mean(1), "late center")
    center = raw["mid"].mean(1) - obs[name + "_midMean"][language].astype(np.float32)
    _close(_array(raw, "vector", (64, d)), center * gate[:, None], "stored offsets")
    return gate.astype(bool)


def policy(raw, obs, name, ep, prior, stops):
    enabled = verify_memory(raw, obs, name)
    shape = (7, 64, 4)
    score = _array(raw, "score", shape)
    pred = (score > 0).astype(np.int64)
    np.testing.assert_array_equal(pred, _array(raw, "pred", shape, "iu"))
    np.testing.assert_array_equal(raw["order"], ep["order"])
    p = np.where(ep["choice"] == 1, ep["weight"], 1.0 - ep["weight"])
    _close(_array(raw, "probability", shape), p[None, :, None], "source memory")
    tokens = _array(raw, "tokens", shape, "iu")
    np.testing.assert_array_equal(tokens, np.broadcast_to(tokens[0], shape))
    early = _array(raw, "early", shape, "biu")
    if early[:6].any() or (tokens <= 0).any():
        raise ValueError("Unexpected early stop or empty report")
    np.testing.assert_array_equal(early[6], stops)
    np.testing.assert_array_equal(pred[[0, 6]], prior)
    # Both direct and unedited internal paths must use the same text.
    _close(score[4], score[0], "erased readout")
    expected = (
        score[0].astype(np.float32) - np.float32(0.5) * (enabled * raw["late"])[:, None]
    )
    _close(score[1], expected, "late direct")
    for k, gate in ((2, enabled), (3, enabled), (5, np.roll(enabled, 32))):
        _close(score[k, ~gate], score[0, ~gate], "disabled edit")
    diag = _array(raw, "diagnostic", (3, 64))
    changes = (diag > 0) != pred[3, :, 0]
    if changes[1:].any() or changes[0, ~enabled].any():
        raise ValueError("Cross-task change, restoration or disabled edit failure")
    return {"pred": pred, "changes": changes.sum(1), "enabled": enabled}


def report():
    from rtm_repair_memodaynewexit_data import read as old

    obs, ep = data.read(8955), data.read(8956)
    prior = old(8952)["pred"]
    rows = [
        policy(
            data.read(8957 + m),
            obs,
            name,
            ep,
            prior[m, [0, 2]],
            old(8950 + m)["early"][2],
        )
        for m, name in enumerate(data.MODELS)
    ]
    return {
        "run": 8959,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8950, 8951, 8952, 8955, 8956, 8957, 8958)],
        "layout": "Signed responses by model, method, policy and request. Changes out of 64 first answers under own negation, other negation and restoration. Enabled only with both required pair orderings. Matched old direct decisions and exits.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8959, "policy"), *report())
