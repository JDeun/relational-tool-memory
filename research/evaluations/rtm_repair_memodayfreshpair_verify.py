"""R9322. Verify weighted normal equations, fresh assignments and paired gains."""

import numpy as np
import rtm_repair_memodayfocuspair_verify as audit
import rtm_repair_memodayfreshpair_data as m
from rtm_repair_memodayfocuspair_panel import _direction, _labels
from rtm_repair_memodayfreshpair_planetarium import ROWS as sky
from rtm_repair_memodayfreshpair_workshop import ROWS as makers
from rtm_repair_memodaylater_verify import _read

eq = np.testing.assert_array_equal
STAGES = (9267, 9268, 9269, 9310, 9311, *range(9316, 9322))


def _panel(old, bank):
    rows = np.asarray(sky + makers)
    if len(sky) != 8 or len(makers) != 8 or rows.shape != (16, 2, 6):
        raise ValueError("Incorrect bilingual panel")
    fresh = set(rows.flat)
    if len(fresh) != 192 or any(not text.strip() for text in fresh):
        raise ValueError("Repeated or empty text")
    for key in ("questions", "reports", "train_questions", "train_reports"):
        if fresh.intersection(old[key].flat):
            raise ValueError("Reuse of an earlier prompt")
    if bank["questions"].shape != (64,) or bank["reports"].shape != (64, 4):
        raise ValueError("Invalid question or report shape")
    for q in range(2):
        slots = 4 * np.arange(16)[:, None] + 2 * q + np.arange(2)
        eq(bank["questions"][slots], rows[..., q])
        eq(bank["reports"][slots], rows[..., 2:])
    return _labels(bank["index"], 931601), _direction(bank, 931602)


def _weighted(train, labels, old, heads):
    """Check the primal gradient directly, without the transformed design."""
    if set(heads) != set(old):
        raise ValueError("Unexpected weighted reader fields")
    for key, value in heads.items():
        if (
            value.shape != old[key].shape
            or value.dtype != np.float64
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid coefficient {key}")
        if not key.endswith("_w"):
            # The unweighted heads were independently checked against training.
            np.testing.assert_allclose(value, old[key], rtol=1e-10, atol=1e-12)
    for name, states in audit._features(train):
        for lang in (0, 1):
            loc, sd, w, bias = (
                heads[name + "_" + field][lang] for field in ("loc", "sd", "w", "bias")
            )
            # Each question contributes four edges with two report roles each.
            x = states[:, lang::2].transpose(1, 2, 0, 3).reshape(256, -1)
            z = (x - loc) / sd
            target = 2.0 * labels[lang::2].reshape(32, 8) - 1
            error = (z @ w).reshape(32, 8) + bias - target
            weighted = error + 3 * (error - error.mean(1, keepdims=True))
            gradient = z.T @ weighted.ravel() + 0.2 * z.shape[1] * w
            scale = 1 + np.max(np.abs(z.T @ target.ravel()))
            if (
                not np.isfinite(gradient).all()
                or w @ w <= 1e-16
                or abs(weighted.mean()) > 1e-8
                or np.max(np.abs(gradient)) > 1e-8 * scale
            ):
                raise ValueError(f"Failed weighted normal equations for {name}, {lang}")


def _decisions(raw, heads, signs, scores, pred):
    first = {"scores": scores[:, :10], "pred": pred[:, :10], "direction": signs}
    audit._decisions(raw, heads, signs, first)
    # Selecting the same residual for both projections gives the original z.
    a, b = (_read(heads, "shared", state) for state in raw["z"])
    expected = np.where(signs[..., None] > 0, a, b)
    np.testing.assert_allclose(
        scores[:, 10], expected, rtol=0, atol=1e-9, equal_nan=False
    )
    eq(pred[:, 10], expected > 0)
    eq(pred, scores > 0)


def _flips(index, signs, pred):
    selected = np.where(signs[0, ..., None] > 0, index[..., 0], index[..., 1])
    flips = np.zeros(2, np.int64)
    for report in range(4):
        mask = selected == report
        eq(mask.sum((0, 2)), 2)
        votes = (pred[0, [0, 10]] * mask).sum((1, 3))
        flips += (votes == 1).sum(1)
    return flips


def _trial(bank, labels, signs, pred, stable):
    metrics = audit._metrics(pred[:, :10], labels, signs)
    # Reuse the audited tenth slot to count self-gating with the same draws.
    extra = audit._metrics(pred[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]], labels, signs)
    for key, value in metrics.items():
        axis = 0 if key == "ci" else 1
        metrics[key] = np.concatenate(
            (value, np.take(extra[key], [-1], axis=axis)), axis=axis
        )
    gain = metrics["hits"][0, 0] - metrics["hits"][0]
    low = metrics["ci"][:, 0]
    agree = metrics["agree"][0]
    useful = (
        stable
        and metrics["both"][0, 0] >= 80
        and metrics["different"][0, 0] >= 64
        and agree[0] >= agree[1] - 4
        and gain[1] >= 24
        and gain[2] >= 8
        and (low[1:3] > 0).all()
    )
    focused = stable and metrics["joint"][0, 0] >= 64 and gain[5] >= 24 and low[5] > 0
    direct = stable and (gain[6:10] >= 8).all() and (low[6:10] > 0).all()
    flips = _flips(bank["index"], signs, pred)
    replace = stable and gain[10] <= 4 and metrics["ci"][10, 1] <= 4 and flips[1] == 0
    return metrics | {
        "stable": stable,
        "useful": useful,
        "focused": focused,
        "direct": direct,
        "candidate": useful and focused and direct,
        "flips": flips,
        "replace": replace,
    }


def _comparisons(expected, pred, labels, signs):
    truth = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    counts = (pred[:, :, 0] == truth).reshape(2, 2, 11, 2, 16, 16).sum((3, 5))
    delta = counts[:, 1, :1] - counts[:, 0][:, [0, 6, 7, 8, 9]]
    draws = np.random.default_rng(927201).integers(16, size=(4096, 16))
    weights = np.stack([np.bincount(row, minlength=16) for row in draws])
    ordered = np.sort(weights @ delta.reshape(10, 16).T, axis=0)
    ci = np.stack([audit._percentile(ordered, q) for q in (1, 39)], axis=1).reshape(
        2, 5, 2
    )
    change = delta.sum(2).astype(float)
    agree = expected["agree"][:, :, 0, 0]
    improve = (
        expected["stable"].all(1)
        & (change[:, 0] >= 8)
        & (ci[:, 0, 0] > 0)
        & (agree[:, 1] >= agree[:, 0] - 4)
    )
    superior = (
        improve
        & expected["candidate"][:, 1]
        & (change[:, 1:] >= 8).all(1)
        & (ci[:, 1:, 0] > 0).all(1)
    )
    return {
        "change": change,
        "changeCI": ci,
        "improve": improve,
        "superior": superior,
        "bothModels": np.asarray(superior.all()),
    }


def check(old, qtrain, qheads, gtrain, gheads, bank, fitted, qraw, graw, policy, score):
    eq(m.MODELS, ("q", "g"))
    eq(m.ARMS, (*audit.ARMS, "selfGate"))
    labels, signs = _panel(old, bank)
    train_labels = _labels(old["train_index"], 926701)
    train_signs = _direction(old)
    eq(policy["direction"], signs)
    if policy["direction"].dtype != np.int64:
        raise ValueError("Invalid direction type")
    if set(fitted) != {"q_" + k for k in qheads} | {"g_" + k for k in gheads}:
        raise ValueError("Unexpected model prefixes")
    for key, dtype in (("scores", np.float64), ("pred", np.int8)):
        a = policy[key]
        if a.shape != (2, 2, 3, 11, 2, 64, 4) or a.dtype != dtype:
            raise ValueError(f"Invalid policy {key}")
    trials = []
    for i, (prefix, width, train, base, raw) in enumerate(
        (("q_", 1024, qtrain, qheads, qraw), ("g_", 1536, gtrain, gheads, graw))
    ):
        train_ok = audit._capture(train, old["train_index"], train_signs, width)
        test_ok = audit._capture(raw, bank["index"], signs, width)
        audit._heads(train, train_labels, base)
        new = {k[2:]: v for k, v in fitted.items() if k.startswith(prefix)}
        _weighted(train, train_labels, base, new)
        general = raw["general"]
        if general.shape != (24, 3) or np.any(general < 0):
            raise ValueError("Invalid general input diagnostics")
        bypass = not general[:, 0].any() and np.array_equal(
            general[:, 1], general[:, 2]
        )
        for j, heads in enumerate((base, new)):
            scores, pred = policy["scores"][i, j], policy["pred"][i, j]
            _decisions(raw, heads, signs, scores, pred)
            stable = (
                train_ok and test_ok and bypass and np.array_equal(scores[0], scores[2])
            )
            trials.append(_trial(bank, labels, signs, pred, stable))

    expected = {
        key: np.stack([trial[key] for trial in trials]).reshape(
            2, 2, *np.shape(trials[0][key])
        )
        for key in trials[0]
    }
    expected.update(_comparisons(expected, policy["pred"], labels, signs))
    if set(expected) != set(score):
        raise ValueError("Unexpected fresh-pair summary fields")
    for key, value in expected.items():
        if score[key].shape != value.shape or score[key].dtype != value.dtype:
            raise ValueError(f"Invalid summary {key}")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=0, atol=1e-10, equal_nan=False
            )
        else:
            eq(score[key], value)
    return {
        "reproduced": np.asarray(True),
        **{k: expected[k] for k in ("improve", "replace", "superior", "bothModels")},
    }


def report():
    return {
        "run": 9322,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in STAGES],
        "layout": "Independent text and experience checks, weighted primal equations, eleven reader paths and paired context intervals separately for each model.",
    }, check(
        *(m.focus.read(n) for n in (9267, 9268, 9269)),
        m.gem.read(9310),
        m.gem.read(9311),
        *(m.read(n) for n in range(9316, 9322)),
    )


if __name__ == "__main__":
    m.io.save(m.file(9322, "verify"), *report())
