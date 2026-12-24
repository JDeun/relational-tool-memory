"""R9491. Reconstruct the SQL histories, shared readers, effects and costs."""

import numpy as np
import rtm_repair_memodayscalelog_data as history
import rtm_repair_memodaytailpair_data as m
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_audit import capture, certify, projections
from rtm_repair_memodaytwincache_audit import audit
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwinnative_audit import decisions, eq, intervals, verify_costs


def replay(bank):
    """Regenerate records, then check each action and posterior independently."""
    for key, a in generate(history.read(9329)["route"], 948301).items():
        eq(bank[key], a)
    sign = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(sign.sum((1, 3)) >= 32, 1, -1))
    rng = np.random.default_rng(945401)
    eq(
        bank["schedule"].reshape(-1, 5),
        np.stack([rng.permutation(5) for _ in range(512 * 16)]),
    )
    if min(bank["ns"].min(), bank["build"], bank["pages"].min()) <= 0:
        raise ValueError("Missing SQL costs")
    audit(bank, bank)


def check_gates(s):
    """An accuracy gain must clear the average and uncertainty thresholds."""
    wins = (s["gain"][:, 0, 0] >= 8) & (s["ci"][:, 0, 0, :, 0] > 0)
    robust = s["gain"][:, 0, 1][:, [1, 3, 4, 5, 6, 7]].min(1) >= -1
    eq(s["effective"], s["restored"] & wins[:, 2])
    eq(s["superior"], s["restored"] & wins[:, 1:].all(1) & robust)
    eq(s["efficient"], s["superior"] & s["resource"].all(1))


def report():
    training = m.focus.read(9267)
    panel = m.read(9482)
    index = panel["index"]
    _labels(index, 948201)
    train_text = set(training["train_questions"].flat) | set(
        training["train_reports"].flat
    )
    test_text = set(panel["questions"].flat) | set(panel["reports"].flat)
    if len(test_text) != 192 or train_text & test_text:
        raise ValueError("Repeated test text or training overlap")
    bank = m.read(9483)
    replay(bank)
    fitted = m.read(9486)
    scores = m.read(9489)["scores"]
    s = m.read(9490)
    eq(scores.shape, (2, 10, 9, 16, 16))
    valid, gradient, errors, neutral = [], [], [], []
    signs = scores[:, :3, 4] > 0
    flips = np.count_nonzero(signs[:, :2] != signs[:, 2:3], axis=(-2, -1))
    for i, width in enumerate((1024, 1536)):
        params = heads(fitted, i)
        train = m.read(9484 + i)
        eq(train["lengths"].shape, (16, 2))
        eq(train["ns"].shape, (16, 3))
        if (
            not all(np.isfinite(a).all() for a in train.values())
            or train["ns"].min() <= 0
            or train["lengths"].min() <= 0
            or (train["lengths"][:, 0] > train["lengths"][:, 1]).any()
        ):
            raise ValueError("Invalid training capture diagnostics")
        gradient.append(certify(train, training["train_index"], params, width))
        raw = m.read(9487 + i)
        valid.append(capture(raw, width) and not flips[i].any())
        errors.append(projections(raw, params, scores[i]))
        neutral.append(raw["neutral"])
        verify_costs(raw, s, i)
    decisions(index, bank, bank, scores, s)
    intervals(s)
    check_gates(s)
    return {
        "run": 9491,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9329, *range(9482, 9491))],
        "layout": (
            "Regenerated histories, SQL transcripts and beliefs, independent ridge normal "
            "equations (x, z, tail by language), maximum score error, timing, paired "
            "intervals and restoration. Hooks include neutral pre/post decision changes "
            "versus off and unbound-logit invariance. Accuracy and efficiency require valid hooks."
        ),
    }, {
        "reproduced": np.asarray(True),
        "hooks": np.asarray(valid),
        "gradient": np.asarray(gradient),
        "scoreError": np.asarray(errors),
        "neutral": np.asarray(neutral),
        "neutralFlips": flips,
        **{key: s[key] & valid for key in ("effective", "superior", "efficient")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9491, "verify"), *report())
