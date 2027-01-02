"""R9539. Recheck overlap from text, hard routing and paired inference."""

from itertools import pairwise

import numpy as np
import rtm_repair_memodayearlygate_data as early
import rtm_repair_memodaytailgate_fit as oldgate
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodayearlygate_verify import check_policy
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_audit import project
from rtm_repair_memodaytwinnative_audit import decisions, eq, intervals


def divide(text):
    """Scan delimiters independently of the production regular expression."""
    text = text.strip()
    stops = [
        i + 1 for i, (a, b) in enumerate(pairwise(text)) if a in ".!?" and b.isspace()
    ]
    if len(stops) != 1:
        return ()
    (cut,) = stops
    return text[:cut], text[cut:].lstrip()


def pairs(s):
    return set(pairwise(ch for ch in s.lower() if ch.isalnum()))


def cue(question, left, right):
    a, b = divide(left), divide(right)
    if not a or not b or (a[0] == b[0]) == (a[1] == b[1]):
        return 0
    common = int(a[1] == b[1])
    words = pairs(question)
    fixed = len(words & pairs(a[common]))
    varied = max(len(words & pairs(x[1 - common])) for x in (a, b))
    return int(varied > fixed) - int(varied < fixed)


def routing(panel, margin, seed, hint, use):
    facts = _labels(panel["index"], seed).reshape(16, 16, 2)
    conflict = facts[..., 0] != facts[..., 1]
    eq(hint.shape, (16, 16))
    eq(hint.dtype, np.int8)
    eq(use.shape, (2, 16, 16))
    eq(use.dtype, np.bool_)
    for row, j in np.ndindex(64, 4):
        question = panel["questions"][row]
        left, right = panel["reports"][row, panel["index"][row, j]]
        bit = cue(question, left, right)
        if bit != hint.flat[4 * row + j] or bit != cue(question, right, left):
            raise AssertionError(("Different overlap hint", row, j))
        if divide(left) and divide(right):
            swapped = [" ".join(reversed(divide(x))) for x in (left, right)]
            if bit != cue(question, *swapped):
                raise AssertionError(("Order effect", row, j))
    original = margin > 0
    eq(use, (hint > 0) | ((hint == 0) & original))
    return np.stack([(a == conflict).mean((1, 2)) for a in (original, use)], axis=-1)


def reroute(scores, tail, selected):
    """Recover new decisions from the previously checked ungated scores."""
    out = np.empty_like(scores)
    out[1:3] = scores[[0, 2]]
    out[5:7] = scores[5:7]
    fallback = scores[2, 4]
    for k in range(9):
        for arm, delta in (
            (0, scores[7, k]),
            (3, scores[5, k] - scores[5, 4]),
            (4, scores[6, k] - scores[6, 4]),
            (7, tail[k]),
        ):
            out[arm, k] = np.where(selected & (k != 4) & (delta != 0), delta, fallback)
    out[8] = out[0, ::-1]
    out[9] = out[0]
    return out


def check_gates(s, hooks):
    score = s["accuracy"]
    better = (score[..., 1] > score[..., 0]).all(0) & (score[1, :, 1] >= 0.7)
    valid = better & hooks & s["restored"]
    wins = (
        (s["gain"][:, 0, 0] >= 8)
        & (s["ci"][:, 0, 0, :, 0] > 0)
        & (s["gain"][:, 0, 1] >= -1)
    )
    eq(s["improved"], valid & wins[:, 1])
    eq(s["superior"], valid & wins[:, 1:].all(-1))


def report():
    import rtm_repair_memodayclausegate_data as m

    hints, policy, s = map(m.read, (9536, 9537, 9538))
    ref = early.read(9523)
    panel = early.read(9518)
    eq(hints["hint"].shape, (2, 16, 16))
    eq(policy["use"].shape, (2, 2, 16, 16))
    eq(policy["scores"].shape, (2, 10, 9, 16, 16))
    accuracy = np.stack(
        [
            routing(data, margin, seed, hints["hint"][i], policy["use"][i])
            for i, (data, margin, seed) in enumerate(
                (
                    (pair.read(9482), oldgate.read(9498)["margin"], 948201),
                    (panel, ref["margin"], 951801),
                )
            )
        ]
    )
    eq(s["accuracy"], accuracy)
    reader, detector = pair.read(9486), oldgate.read(9497)
    errors = []
    for i in range(2):
        raw, head = early.read(9521 + i), heads(reader, i)
        check_policy(raw, head, heads(detector, i), ref, i)
        tail = project(raw["shifted"][1], head, "tail") - project(
            raw["h"], head, "tail"
        ).mean(0)
        expected = reroute(ref["scores"][i], tail, policy["use"][1, i])
        result = policy["scores"][i]
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9, equal_nan=False)
        eq(result > 0, expected > 0)
        errors.append(np.max(np.abs(result - expected)))
    bank = early.read(9519)
    decisions(panel["index"], bank, bank, policy["scores"], s)
    eq(s["hits"][:, :, :, 1], early.read(9524)["hits"][:, :, :, 0])
    intervals(s)
    check_gates(s, early.read(9525)["hooks"])
    return {
        "run": 9539,
        "registration": m.REG,
        "sources": [
            m.PINS[k]
            for k in (
                9482,
                9486,
                9497,
                9498,
                9518,
                9519,
                *range(9521, 9526),
                9536,
                9537,
                9538,
            )
        ],
        "layout": "Manual delimiter scan, reversed pairs and sentence order, routing and held-out fact bits, projected scores, paired intervals and both adoption gates.",
    }, {
        "reproduced": np.asarray(True),
        "accuracy": accuracy,
        "scoreError": np.asarray(errors),
        "improved": s["improved"],
        "superior": s["superior"],
    }


if __name__ == "__main__":
    import rtm_repair_memodayclausegate_data as m

    m.io.save(m.file(9539, "verify"), *report())
