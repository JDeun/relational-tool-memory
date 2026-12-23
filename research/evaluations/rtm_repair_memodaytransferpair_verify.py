"""R9328. Audit the crossed training and inference representations by backbone."""

import numpy as np
import rtm_repair_memodayfocuspair_verify as audit
import rtm_repair_memodaytransferpair_data as m
from rtm_repair_memodayfocuspair_panel import _direction, _labels
from rtm_repair_memodayfreshpair_verify import _flips
from rtm_repair_memodaylater_verify import _read
from rtm_repair_memodaytransferpair_archive import ROWS as archive
from rtm_repair_memodaytransferpair_camp import ROWS as camp

eq = np.testing.assert_array_equal
STAGES = (9267, 9268, 9269, 9310, 9311, 9316, *range(9323, 9328))
SEED = 932701


def _panel(old, previous, bank):
    rows = np.asarray(archive + camp)
    if len(archive) != 8 or len(camp) != 8 or rows.shape != (16, 2, 6):
        raise ValueError("Incorrect bilingual panel")
    texts = set(rows.flat)
    if len(texts) != 192 or any(not text.strip() for text in texts):
        raise ValueError("Repeated or empty text")
    for source, prefix in ((old, "train_"), (old, ""), (previous, "")):
        for key in ("questions", "reports"):
            if texts.intersection(source[prefix + key].flat):
                raise ValueError("Reuse of an earlier question or report")
    if bank["questions"].shape != (64,) or bank["reports"].shape != (64, 4):
        raise ValueError("Invalid question or report shape")
    for q in range(2):
        slots = 4 * np.arange(16)[:, None] + 2 * q + np.arange(2)
        eq(bank["questions"][slots], rows[..., q])
        eq(bank["reports"][slots], rows[..., 2:])
    return _labels(bank["index"], 932301), _direction(bank, 932302)


def _decisions(raw, heads, signs, scores, pred):
    policy = {"direction": signs, "scores": scores[:, :10], "pred": pred[:, :10]}
    audit._decisions(raw, heads, signs, policy)
    for arm, fitted, state in ((10, "shared", "z"), (11, "post", "h")):
        left, right = (_read(heads, fitted, v) for v in raw[state])
        expected = np.where(signs[..., None] > 0, left, right)
        np.testing.assert_allclose(
            scores[:, arm], expected, rtol=0, atol=1e-9, equal_nan=False
        )
        eq(pred[:, arm], expected > 0)
    eq(pred, scores > 0)


def _contrasts(pred, labels, signs):
    # Keep both questions, languages, institutions and all four edges together.
    truth = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    hits = (pred == truth).reshape(3, 12, 2, 16, 16).sum((2, 4))
    hh, hz, zh, zz = hits[0, [0, 10, 11, 7]]
    differences = np.stack(
        (
            hz - zz,
            hh - hz,
            zh - zz,
            hh - zh,
            (hh - zh) - (hz - zz),
            hz - hits[0, 6],
            hz - hits[0, 8],
            hz - hits[0, 9],
            hits[1, 10] - hits[1, 0],
        )
    )
    draws = np.random.default_rng(SEED).integers(16, size=(4096, 16))
    freq = np.stack([np.bincount(row, minlength=16) for row in draws])
    ordered = np.sort(freq @ differences.T, axis=0)
    bounds = np.column_stack([audit._percentile(ordered, q) for q in (1, 39)])
    return differences.sum(1).astype(float), bounds


def _summary(index, labels, signs, pred, stable):
    metrics = audit._metrics(pred, labels, signs, seed=SEED)
    flips = _flips(index, signs, pred)
    effect, bounds = _contrasts(pred, labels, signs)
    gain = metrics["hits"][0, 0] - metrics["hits"][0]
    low = metrics["ci"][:, 0]
    eq(gain[10], effect[1])
    eq(metrics["ci"][10], bounds[1])
    agree = metrics["agree"][0]
    both = metrics["both"][0]
    joint = metrics["joint"][0]
    useful = (
        stable
        and both[0] >= 80
        and metrics["different"][0, 0] >= 64
        and agree[0] >= agree[1] - 4
        and gain[1] >= 24
        and gain[2] >= 8
        and (low[1:3] > 0).all()
    )
    direct = stable and (gain[6:10] >= 8).all() and (low[6:10] > 0).all()
    focused = stable and joint[0] >= 64 and gain[5] >= 24 and low[5] > 0
    candidate = useful and direct and focused
    training = stable and effect[0] >= 8 and bounds[0, 0] > 0
    # The lower bound for hz minus hh is the negated upper bound for hh minus hz.
    replace = stable and effect[1] <= 4 and bounds[1, 1] <= 4 and flips[1] == 0
    safe = replace and effect[8] >= -4
    practical = (
        safe
        and training
        and (effect[5:8] >= 8).all()
        and (bounds[5:8, 0] > 0).all()
        and both[10] >= 80
        and joint[10] >= 64
    )
    return metrics | {
        "effect": effect,
        "bounds": bounds,
        "flips": flips,
        "stable": stable,
        "useful": useful,
        "direct": direct,
        "focused": focused,
        "candidate": candidate,
        "trainGain": training,
        "replace": replace,
        "safe": safe,
        "practical": practical,
        "internal": candidate and gain[10] >= 8 and low[10] > 0,
    }


def check(
    old, qtrain, qheads, gtrain, gheads, previous, bank, qraw, graw, policy, score
):
    eq(m.ARMS, (*audit.ARMS, "hz", "zh"))
    labels, signs = _panel(old, previous, bank)
    train_labels = _labels(old["train_index"], 926701)
    train_signs = _direction(old)
    eq(policy["direction"], signs)
    if policy["direction"].dtype != np.int64:
        raise ValueError("Invalid direction type")
    for key, dtype in (("scores", np.float64), ("pred", np.int8)):
        a = policy[key]
        if a.shape != (2, 3, 12, 2, 64, 4) or a.dtype != dtype:
            raise ValueError(f"Invalid policy {key}")
    outcomes = []
    for i, (width, train, heads, raw) in enumerate(
        ((1024, qtrain, qheads, qraw), (1536, gtrain, gheads, graw))
    ):
        train_ok = audit._capture(train, old["train_index"], train_signs, width)
        test_ok = audit._capture(raw, bank["index"], signs, width)
        audit._heads(train, train_labels, heads)
        scores, pred = policy["scores"][i], policy["pred"][i]
        _decisions(raw, heads, signs, scores, pred)
        general = raw["general"]
        if general.shape != (24, 3) or np.any(general < 0):
            raise ValueError("Invalid general input diagnostics")
        stable = (
            train_ok
            and test_ok
            and not general[:, 0].any()
            and np.array_equal(general[:, 1], general[:, 2])
            and np.array_equal(scores[0], scores[2])
        )
        outcomes.append(_summary(bank["index"], labels, signs, pred, stable))

    if set(score) != set(outcomes[0]):
        raise ValueError("Unexpected transfer summary fields")
    for key, value in score.items():
        expected = np.stack([result[key] for result in outcomes])
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"Invalid summary {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                value, expected, rtol=0, atol=1e-10, equal_nan=False
            )
        else:
            eq(value, expected)
    return {
        "reproduced": np.asarray(True),
        **{
            k: score[k]
            for k in ("trainGain", "replace", "safe", "practical", "internal")
        },
    }


def report():
    return {
        "run": 9328,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in STAGES],
        "layout": "Verified fresh prompts and joins, original model-specific ridge systems, both crossed paths, context-level factorial effects, partner switches and all per-model decisions.",
    }, check(
        *(m.focus.read(n) for n in (9267, 9268, 9269)),
        m.gem.read(9310),
        m.gem.read(9311),
        m.fresh.read(9316),
        *(m.read(n) for n in range(9323, 9328)),
    )


if __name__ == "__main__":
    m.io.save(m.file(9328, "verify"), *report())
