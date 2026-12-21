"""R6557. Paired switches when total evidence is unchanged."""

import numpy as np
import rtm_repair_drift_compare as compare

PINS = compare.PINS
io = compare.io
score = compare.score
DEST = score.data.file(6557, "switch")


def report():
    y = io.load(score.DEST, PINS[6540])
    z = io.load(score.policy.trust.DEST, PINS[6536])
    w = io.load(compare.ablate.belief.DEST, PINS[6546])["weight"][:, 0]
    parts = io.load(score.stream.mass.previous.score.channel.DEST, PINS[6412])["part"]
    xy = parts[z["observed"]].sum(-1) * w
    signed = xy[..., 0] * xy[..., 1]
    masks = np.stack([signed > 0, signed < 0, signed == 0], 2)
    full = io.load(score.data.file(6549, "alternative"), PINS[6549])["choice"][:, :, 0]
    same = io.load(compare.ablate.DEST, PINS[6555])["choice"][:, :, 2]
    result = io.load(compare.DEST, PINS[6556])
    switches = (full != same).mean((-2, -1))
    delta = 0.21375 * (full[:, :, 0] - same[:, :, 0]) * y["edge"]
    share = masks.mean((-2, -1))
    effect = (delta[:, :, :, None] * masks[:, None]).mean((-2, -1))
    split = np.divide(
        effect, share[:, None], out=np.zeros_like(effect), where=share[:, None] > 0
    )
    np.testing.assert_allclose(
        effect.sum(3), result["diff"][:, :, 2], rtol=0, atol=1e-12
    )
    changes = np.stack(
        [np.maximum(delta, 0).mean((-2, -1)), np.maximum(-delta, 0).mean((-2, -1))], -1
    )
    np.testing.assert_allclose(
        changes[..., 0] - changes[..., 1], effect.sum(3), rtol=0, atol=1e-12
    )
    return {
        "run": 6557,
        "registration": compare.ablate.channels.REG,
        "freeze": compare.FREEZE,
        "sources": [PINS[i] for i in (6412, 6536, 6540, 6546, 6549, 6555, 6556)],
        "layout": "Sign changes by model, seed, head, scenario, group. Contribution to internal difference from conflict, agreement, zero source AFTER weighting, before population axis. Split is conditional on nonempty, zero where empty. Changes give improvements and losses relative to equal split.",
    }, {
        "switch": switches,
        "share": share,
        "effect": effect,
        "split": split,
        "changes": changes,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
