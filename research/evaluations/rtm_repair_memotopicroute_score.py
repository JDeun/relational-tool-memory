"""R8093. Separate semantic record selection from a correct downstream action."""

import numpy as np
import rtm_repair_memotopic_data as source
import rtm_repair_memotopicroute_policy as p

io, PINS = p.io, p.PINS
LOCK = "43540ebb2f6b12f09dd7e42a63b165c5fb9538611c6198c6570809a0464944fa"
COMMIT = "aa75d3ae86d25c85091fb3b630f44fec24d68e52"
DEST = p.file(8093, "score")


def evaluate(d, h):
    margin = h["margin"]
    if not np.isfinite(margin).all() or margin.shape != (2, 256, 3):
        raise ValueError("Expected three finite selector outputs")
    side = 1 - 2 * d["match"][256:].astype(int)
    hits = margin * side[None, :, None] > 0
    retrieved = hits.reshape(2, 32, 2, 4, 3)[:, :, 1].all(2)
    decisions = np.concatenate((h["read"], h["action"]), 2)
    correct = (
        (decisions == d["target"][None, 256:, None, :]).all(-1).reshape(2, 32, 2, 4, 5)
    )
    won = correct[:, :, 1].all(2)
    realized = won[:, :, :2]
    clear = correct[:, :, 0, :, :2].mean((1, 2))
    matches = retrieved[:, :, 1:]
    gained = matches.mean(1) - retrieved[:, :, :1].mean(1)
    converted = (matches & realized).sum(1)
    total = matches.sum(1)
    retention = np.divide(converted, total, out=np.full((2, 2), -1.0), where=total > 0)
    tied = (margin == 0).sum(1)
    swap = np.sign(margin[:, np.arange(256) ^ 2]) + np.sign(margin)
    inconsistent = (swap != 0).sum(1) // 2
    choice = (gained >= 0.05) & (tied[:, 1:] == 0) & (inconsistent[:, 1:] == 0)
    applied = (retention >= 0.80) & (clear >= 0.95)
    agreement = (h["read"] == h["action"][:, :, 1:]).all(-1).reshape(2, 32, 2, 4, 2)
    return {
        "retrieved": retrieved,
        "realized": realized,
        "gain": gained,
        "retention": retention,
        "clear": clear,
        "converted": converted,
        "lost": (matches & ~realized).sum(1),
        "rescued": (~matches & realized).sum(1),
        "direct": won[:, :, 2:],
        "ties": tied,
        "orderErrors": inconsistent,
        "choice": choice,
        "applied": applied,
        "passed": choice & applied,
        "agreement": agreement.mean((1, 3)),
    }


def report():
    if PINS[8092] != LOCK:
        raise ValueError("Expected frozen selector outputs")
    d = io.load(source.DEST, PINS[8086])
    h = io.load(p.DEST, LOCK)
    return {
        "run": 8093,
        "registration": p.REG,
        "sources": [PINS[8086], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Providers with four correct selections, successful use among those providers, and exact neural versus direct agreement for clear and ambiguous inputs. Retention -1 marks no correct provider.",
    }, evaluate(d, h)


if __name__ == "__main__":
    io.save(DEST, *report())
