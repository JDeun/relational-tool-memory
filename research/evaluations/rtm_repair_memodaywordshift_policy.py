"""R9544. Seal nine reliability levels of each path before joining histories."""

import numpy as np
import rtm_repair_memodaytailgate_fit as gate
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywordshift_data as m
from rtm_repair_memodayearlygate_policy import decode
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayreflect_linear import predict


def route(original, hint, absolute):
    """Compare endpoint predictions, then apply the selected posterior delta."""
    scores = original["scores"].copy()
    if (
        scores.shape != (10, 9, 16, 16)
        or hint.shape != (16, 16)
        or absolute.shape != (2, 16, 16)
        or not np.isin(hint, (-1, 0, 1)).all()
        or not all(np.isfinite(x).all() for x in (absolute, scores, original["margin"]))
    ):
        raise ValueError("Invalid endpoints or lexical evidence")
    ends = np.stack((absolute, scores[5, [0, 8]], scores[6, [0, 8]]))
    change = (ends > 0).sum(axis=1) == 1
    learned = original["margin"] > 0
    lexical = np.where(hint, hint > 0, learned)
    use = np.stack([change[0], lexical, learned, change[1], change[2]])
    midpoint = scores[2].copy()
    for arm in range(3):
        scores[arm] = np.where(use[arm], scores[7], midpoint)
    for dest, src, pick in ((3, 5, 3), (4, 6, 4), (7, 6, 1)):
        diff = scores[src] - scores[src, 4]
        scores[dest] = np.where(use[pick] & (diff != 0), diff, midpoint)
    scores[8] = scores[0, ::-1]
    scores[9] = scores[0]
    return use, scores


def report():
    reader, detector = pair.read(9486), gate.read(9497)
    hint = m.read(9540)["hint"]
    rows = []
    for i in range(2):
        raw, head = m.read(9542 + i), heads(reader, i)
        original = decode(raw, head, heads(detector, i))
        ends = np.stack([predict(raw["shifted"][0, k], head, "avgZ") for k in (0, 8)])
        rows.append(route(original, hint, ends.reshape(2, 16, 16)))
    return {
        "run": 9544,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9486, 9497, 9540, 9542, 9543)],
        "arms": m.ARMS,
        "layout": "Five endpoint or relevance selectors. Ten paths for all nine reliability levels. No query history or answers.",
    }, {"use": np.stack([r[0] for r in rows]), "scores": np.stack([r[1] for r in rows])}


if __name__ == "__main__":
    m.io.save(m.file(9544, "policy"), *report())
