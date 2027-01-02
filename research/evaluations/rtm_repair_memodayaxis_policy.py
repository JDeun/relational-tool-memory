"""R8995. Assert internal edits, external score formulas and recovery before grading."""

import numpy as np
import rtm_repair_memodayaxis_data as data


def check(raw, ep):
    eq = np.testing.assert_array_equal
    eq(raw["order"], ep["order"])
    eq(np.sort(ep["order"], axis=1), np.tile(np.arange(7), (16, 1)))
    score = raw["score"]
    if score.shape != (7, 2, 64, 4) or not np.isfinite(score).all():
        raise ValueError("Expected finite scores")
    p = ep["prob"][[0, 0, 0, 0, 0, 0, 1]]
    early = (np.maximum(p, 1 - p)[..., None] >= 0.7) & (np.abs(raw["mid"]) >= 0.75)
    eq(raw["early"], early)
    eq(raw["pred"], score > 0)
    eq(score[early], raw["mid"][early])
    eq(score[0], score[3])
    for key in ("tokens", "early", "mid"):
        for k in range(1, 6):
            eq(raw[key][0], raw[key][k])
    for key in ("q", "delta"):
        for k in (2, 3, 5):
            eq(raw[key][1], raw[key][k])
    gate = raw["gate"].astype(bool)[None, :, None]
    live = gate & ~early[1]
    expected = 0.5 * (raw["q"][1] - raw["mid"][1]) * live
    np.testing.assert_allclose(raw["delta"][1], expected, rtol=1e-6, atol=1e-6)
    eq(score[1][~live], score[0][~live])
    np.testing.assert_allclose(score[2], score[0] + expected, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(
        score[5],
        score[0] - 0.5 * raw["late"][None, :, None] * live,
        atol=1e-6,
        rtol=1e-6,
    )
    pos = early[1, 0].argmin(-1)
    eq(raw["positions"], pos)
    original = score[1, 0, np.arange(64), pos]
    own, other, restored = raw["diagnostic"]
    eq(other, original)
    eq(restored, original)
    return {
        "pred": raw["pred"].astype(np.int64),
        "ownChanges": np.sum((own > 0) != (original > 0)),
        "ownScoreChanges": np.sum(own != original),
        "trusted": live.sum(),
        "edits": np.sum(score[1] != score[0]),
        "earlyCount": early.sum((1, 2, 3)),
        "drift": np.max(raw["general"][:, 0]),
    }


def report():
    ep = data.read(8992)
    rows = [check(data.read(n), ep) for n in (8993, 8994)]
    return {
        "run": 8995,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8991, 8995)],
        "layout": "Before scoring. Held fixed report and early exits for paths 0-5. Checked both late controls, erased score equivalence, other-slot isolation and restoration. Forced unrelated logits audited separately.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8995, "policy"), *report())
