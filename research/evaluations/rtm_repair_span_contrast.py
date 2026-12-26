"""R6635. Conditional replay for every paired variant on locked forced choices."""

import numpy as np
import rtm_repair_span_intent as intent
import rtm_repair_span_protect as protect

score = protect.score
data = score.data
io = score.io
PINS = score.PINS
DEST = data.file(6635, "contrast")


def report():
    v, ticket, _ = score.inputs()
    active = intent.stack()
    coeff = io.load(score.old.DEST, PINS[6596])["edge"][list(score.policy.CONDITIONS)]
    target = (
        1 - 2 * io.load(protect.previous.DEST, PINS[6598])["literalGold"][:, 0][ticket]
    )
    shape = (2, 2, 8, len(score.policy.HEADS), *ticket.shape[:-1])
    path, literal, loss = (np.empty(shape) for i in range(3))
    for m in range(2):
        action, raw = v[m, :, 0], v[m, :, 1]
        off = raw[:, 1:2] == target
        for a in range(8):
            use = active[m, a, ticket]
            picked = np.where(use, action, action[:, 1:2])
            correct = np.where(active[m, a, ticket + 48], raw == target, off)
            path[m, :, a] = score.old.measure(picked, coeff)
            literal[m, :, a] = correct.mean(-1)
            loss[m, :, a] = (off & ~correct).mean(-1)
    # Reuse the two sentinel slots only inside the ordinary assessor.
    always = np.ones((2, 1, 120), bool)
    batch = np.concatenate([active, always, ~always], 1)
    general = np.concatenate(
        [
            protect.ordinary(batch[:, [*range(i, i + 4), 8, 9, 8, 9]])[:, :, :, :4]
            for i in (0, 4)
        ],
        axis=3,
    )
    x = io.load(score.DEST, PINS[6628])
    y = io.load(protect.DEST, PINS[6629])
    for a, b in [
        (path, x["path"]),
        (literal, y["path"]),
        (loss, y["loss"]),
        (general, y["general"]),
    ]:
        np.testing.assert_array_equal(
            a[:, :, 7] if a is not general else a[:, :, :, 7],
            b[:, :, 0] if a is not general else b[:, :, :, 0],
        )
    rate = path.mean(-1)
    return {
        "run": 6635,
        "registration": intent.paired.REG,
        "freeze": score.FREEZE,
        "heads": score.policy.HEADS,
        "gates": intent.HEADS,
        "sources": [
            PINS[n]
            for n in (6591, 6596, 6598, 6622, 6625, 6626, 6627, 6628, 6629, 6633)
        ],
        "layout": "Paired and ordinary activation methods on identical forced choices. Last gate must reproduce R6628/29 primary paths and protection.",
    }, {
        "path": path,
        "rate": rate,
        "literal": literal,
        "loss": loss,
        "general": general,
        **score.compare(rate),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
