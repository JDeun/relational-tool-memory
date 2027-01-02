"""R7685. Recover single-display choices independently from ten logit contrasts."""

import numpy as np
import rtm_repair_memosymmetry_data as src
from rtm_repair_apimemo_verify import _check


def _gap(x, shape):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Unexpected single-display logits")
    values = x.astype(np.float64, copy=False)
    return values[..., 0] - values[..., 1]


def decisions(raw):
    if len(raw) != 2:
        raise ValueError("Both models are required")
    vote = np.empty((2, 4, 1024, 10), np.int8)
    for m, r in enumerate(raw):
        baseline = _gap(r["off"], (1024, 2))
        by_mode = _gap(r["logits"], (4, 8, 1024, 2))
        fixed = _gap(r["fixedLogits"], (4, 1024, 2))
        # A row produces one vote regardless of its opposite answer order.
        for world in range(4):
            main, left, right, external = by_mode[world, :4]
            rotate = by_mode[world, 7]
            change = fixed[world] - baseline
            margins = np.column_stack(
                (
                    main,
                    main - baseline,
                    main - left - right + baseline,
                    left + right - 2 * baseline,
                    rotate,
                    rotate - baseline,
                    fixed[world],
                    change,
                    baseline,
                    external - baseline,
                )
            )
            if not np.isfinite(margins).all():
                raise ValueError("Nonfinite contrast")
            vote[m, world] = np.where(abs(margins) <= 1e-12, 0, np.sign(margins))
    return vote


def recount(vote):
    if (
        vote.shape != (2, 4, 1024, 10)
        or vote.dtype.kind != "i"
        or not np.isin(vote, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid single-display votes")
    item, lang, lf, rf, rev = src.ROWS.T
    # Credit each display before any aggregation. Use both rule identities
    # as displayed and the question's final A/B reversal.
    credit = np.empty_like(vote)
    for w, (left, right) in enumerate(src.WORLDS):
        same = (left ^ lf) == (right ^ rf)
        first_option = same != (rev == 1)
        target = np.where(first_option, 1, -1)
        credit[:, w] = 1 + vote[:, w] * target[:, None]

    def summarize(labels, n):
        return np.stack(
            [credit[:, :, labels == k].mean((1, 2)) / 2 for k in range(n)], axis=1
        )

    overall = credit.mean((1, 2)) / 2
    groups = summarize(item // 4, 16)
    language = summarize(lang, 2)
    np.testing.assert_array_equal(groups.mean(1), overall)
    np.testing.assert_array_equal(language.mean(1), overall)
    # Compare choices only for the disagreement diagnostic. A tie differs
    # from either signed choice and matches a tie in the other order.
    np.testing.assert_array_equal(src.ROWS[rev == 0, :4], src.ROWS[rev == 1, :4])
    disagree = (vote[:, :, rev == 0] != -vote[:, :, rev == 1]).mean((1, 2))
    return {
        "overall": overall,
        "groups": groups,
        "language": language,
        "disagree": disagree,
    }


def verify(raw, z, y):
    vote = decisions(raw)
    _check({"vote": z["vote"]}, {"vote": vote})
    result = recount(vote)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memodisplay_policy as p

    raw = [p.io.load(src.file(n, m), p.PINS[n]) for n, m in enumerate(src.MODELS, 7672)]
    z = p.io.load(p.file(7683, "policy"), p.PINS[7683])
    y = p.io.load(p.file(7684, "score"), p.PINS[7684])
    return {
        "run": 7685,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7672, 7673, 7683, 7684)],
        "layout": "Rebuild ten one-display choices. Score each answer separately before aggregating by language and family. Compare reversed choices only to measure disagreement.",
    }, verify(raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memodisplay_policy as p

    p.io.save(p.file(7685, "verify"), *report())
