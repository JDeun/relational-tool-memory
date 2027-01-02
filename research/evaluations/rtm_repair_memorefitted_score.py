"""R7744. Compare three context sources under identical refitting rules."""

import numpy as np
import rtm_repair_memocontext_policy as earlier
import rtm_repair_memorefitted_policy as p
from rtm_repair_memobind_score import holm
from rtm_repair_memodisplay_score import target

io, PINS = p.io, p.PINS
LOCK = "2e87d459275e4b7b5f989e7582c5fda924edb25ce710a4b7952d610eb7bd27ce"
COMMIT = "724f492114a9c87061dfc1793b14d81f96a3d8bc"
DEST = p.file(7744, "score")
REFERENCES = np.array([0, 10, 11, 12, 13, 20, 21, 22, 23])


def evaluate(z, ref):
    v = z["vote"]
    w = ref["vote"]
    if (
        v.shape != (3, 4, 1024, 3)
        or w.shape != (2, 4, 1024, 36)
        or not all(np.isin(u, (-1, 0, 1)).all() for u in (v, w))
    ):
        raise ValueError("Bad votes")
    answers = target()[None, :, :, None]
    points = ((1 + answers * v) / 2).reshape(3, 4, 16, 4, 2, 8, 3)
    groups = points.mean((1, 3, 4, 5))
    language = points.mean((1, 2, 3, 5))
    overall = groups.mean(1)
    diff = groups[1:] - groups[:1]
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    probs = (np.abs(signs @ diff) >= abs(diff.sum(1))[:, None]).mean(1)
    adjusted = holm(probs)
    gain = diff.mean(1)
    retain = (
        (gain[:, 0] >= 0.01)
        & (adjusted[:, 0] <= 0.05)
        & (language[1:, :, 0] > language[:1, :, 0]).all(1)
    )
    baseline = ((1 + answers * w[..., REFERENCES]) / 2).mean((1, 2))
    return {
        "overall": overall,
        "language": language,
        "groups": groups,
        "gain": gain,
        "p": probs,
        "adjusted": adjusted,
        "retain": retain,
        "baseline": baseline,
        "refs": REFERENCES,
        "rawDelta": overall[0, None, :, None] - baseline[:, None, :],
        "agreement": (v[1:] == v[:1]).mean((1, 2)),
    }


def report():
    if PINS[7743] != LOCK:
        raise ValueError("Altered vote file")
    return {
        "run": 7744,
        "registration": p.REG,
        "sources": [PINS[7740], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Each backbone versus unweighted evidence. Holm across both backbones and all three readouts. The first column is primary. Baselines retain R7740 column indices.",
    }, evaluate(io.load(p.DEST, LOCK), io.load(earlier.DEST, PINS[7740]))


if __name__ == "__main__":
    io.save(DEST, *report())
