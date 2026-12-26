"""R9011. Freeze raw answers after checking setup, late arithmetic, and restoration."""

import numpy as np
import rtm_repair_memodaypacked_data as data


def check(raw, ep):
    eq = np.testing.assert_array_equal
    for key, n in (("order", 6), ("setupOrder", 2)):
        eq(raw[key], ep[key])
        eq(np.sort(raw[key], axis=-1), np.tile(np.arange(n), (len(ep[key]), 1)))
    score = raw["score"]
    refs = raw["scores"]
    if score.shape != (6, 4, 64, 4) or refs.shape != (2, 5, 64, 2, 2):
        raise ValueError("Unexpected setup or serving trace")
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ValueError("Non-finite record")
    gate = (refs[..., 0] > refs[..., 1]).all(-1)
    eq(gate, raw["gate"])
    shift = np.where(gate, -0.5 * refs[..., 1, :].mean(-1), 0)
    eq(shift, raw["shift"])
    p = ep["prob"][[0, 0, 0, 0, 1, 1]]
    eq(p[0] > 0.5 + 1e-12, p[4] > 0.5 + 1e-12)
    early = (np.maximum(p, 1 - p)[..., None] >= 0.70) & (np.abs(raw["mid"]) >= 0.75)
    eq(early, raw["early"])
    eq(score[early], raw["mid"][early])
    eq(raw["pred"], score > 0)
    eq(score[0], score[3])
    for k in range(1, 6):
        eq(raw["mid"][k], raw["mid"][0])
        eq(raw["tokens"][k], raw["tokens"][0])
    for k in (0, 4):
        out = 2 if k == 0 else 5
        eq(score[out], score[k] + np.where(early[k], 0, shift[1, 0][None, :, None]))
    inactive = early[1] | ~gate[1, 0][None, :, None]
    eq(score[1][inactive], score[0][inactive])
    j = early[1, 0].argmin(-1)
    eq(j, raw["positions"])
    own, other, restored = raw["diagnostic"]
    original = score[1, 0, np.arange(64), j]
    eq(other, original)
    eq(restored, original)
    return {
        "pred": raw["pred"].astype(np.int64),
        "ownChanges": np.sum((own > 0) != (original > 0)),
        "ownScoreChanges": np.sum(own != original),
        "earlyCount": early.sum((1, 2, 3)),
        "changed": np.sum(score[1] != score[0]),
        "gateMismatch": (gate[1] != gate[0]).sum(-1),
        "approved": gate.sum(-1),
        "maxDelta": np.abs(shift[1] - shift[0]).max(-1),
        "drift": np.max(raw["general"][:, 0]),
    }


def report():
    ep = data.read(9008)
    rows = [check(data.read(k), ep) for k in (9009, 9010)]
    return {
        "run": 9011,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(9007, 9011)],
        "layout": "Seven checks before grading. Setup gates and signs, shared sources, early stopping, late offsets, erased baseline, address isolation and restoration. Answers by model, path, world, question and report.",
    }, {k: np.stack([v[k] for v in rows]) for k in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(9011, "policy"), *report())
