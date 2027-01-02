"""R9285. Replay source corrections and count answer transfer by field and context."""

import numpy as np
import rtm_repair_memodayfieldanswers_measure as m
from rtm_repair_memodayfocuspair_panel import validate
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal
READERS = [0, 1, 6, 7, 8, 9]


def _routes(bank, signs, trace, raw):
    grid = (64, 4, 64, 5)
    for name, shape in (
        ("sign", (*grid, 2, 64)),
        ("restored", (*grid, 2, 64)),
        ("base", (2, 64)),
    ):
        if raw[name].shape != shape or raw[name].dtype != np.int8:
            raise ValueError(f"Unexpected {name} relationship")
    observed = trace["bits"][..., :16]
    second = trace["decision"]
    if observed.shape != (*grid, 16) or second.shape != observed.shape:
        raise ValueError("Missing field choices")
    choice = np.stack((observed, second), axis=-1)
    if not np.isin(choice, (0, 1)).all():
        raise ValueError("Invalid source choice")
    choice = choice.astype(np.int8)
    eq(trace["past"], signs[0, 0, ::4] > 0)
    eq(raw["base"], signs[0])
    # Follow the second address before any change. Both actions reverse
    # together for the selected field, in both language slots.
    left, right = bank["left"], bank["right"][0]
    match = left[..., 1, None] == right[..., 0]
    eq(match.sum(-1), 1)
    outcome = (match * right[..., 1]).sum(-1).astype(np.int8)
    for tenant in (0, 1):
        base = outcome[tenant].reshape(16, 2, 2)
        eq(2 * base.reshape(64) - 1, raw["base"][tenant])
        changed = choice[..., None] ^ base
        restored = changed ^ choice[..., None]
        eq(raw["sign"][..., tenant, :], (2 * changed - 1).reshape(*grid, 64))
        eq(raw["restored"][..., tenant, :], (2 * restored - 1).reshape(*grid, 64))
    return choice


def _actions(policy, signs, labels):
    eq(policy["direction"], signs)
    scores = policy["scores"][0, READERS]
    if scores.shape != (6, 2, 64, 4) or not np.isfinite(scores).all():
        raise ValueError("Missing clean endpoint scores")
    pred = scores > 0
    eq(pred, policy["pred"][0, READERS])
    eq(pred[1, 0], pred[1, 1])
    use_b = (signs[0] < 0).astype(int)
    truth = labels[np.arange(64)[None, :, None], np.arange(4), use_b[..., None]]
    return pred.reshape(6, 2, 16, 2, 8), truth.reshape(2, 16, 2, 8)


def _counts(choice, change, pred, truth):
    if change.shape != (64, 4, 64, 16, 2) or not np.isin(change, (0, 1)).all():
        raise ValueError("Missing realized field changes")
    eq(choice[..., 0], np.broadcast_to(change[..., None, :, 0], choice[..., 0].shape))
    by = np.zeros((64, 4, 16, 6, 5), np.int64)
    last = np.zeros((64, 16, 6, 5), np.int64)
    # Within one context and field, each step contributes the number
    # correct across two institutions, two languages and four report edges.
    # Reverse forecasts and targets separately to preserve agreement pairs.
    for guessed, forecast in enumerate((pred, pred[:, ::-1])):
        for actual, target in enumerate((truth, truth[::-1])):
            correct = (forecast == target).sum((1, 4))
            event = (choice == guessed) & (change[:, :, :, None] == actual)
            by += np.einsum("hpscf,rcf->hpcrs", event.sum(2), correct)
            last += np.einsum("hscf,rcf->hcrs", event[:, 2, 48:].sum(1), correct)
    for counts in (by, last):
        # A source-blind reader cannot benefit from choosing different sites.
        off = counts[..., 1, :]
        eq(off, np.broadcast_to(off[..., :1], off.shape))
    return by, last


def _effects(by, last):
    retained, permanent = by[:, 0], by[:, 1]
    main = permanent[..., 0, 2]
    # Keep context totals intact. A final-quarter step receives four
    # times the weight so every contrast uses a denominator of 64 steps.
    delta = np.stack(
        (
            main - permanent[..., 0, 0],
            retained[..., 0, 2] - retained[..., 0, 0],
            *(main - permanent[..., j, 2] for j in range(1, 6)),
            retained[..., 0, 2] - retained[..., 0, 1],
            main - permanent[..., 0, 1],
            4 * (last[..., 0, 4] - last[..., 0, 2]),
        ),
        axis=-1,
    )
    rng = np.random.default_rng(928401)

    def sample(n):
        draws = rng.integers(n, size=(4096, n))
        return np.stack([np.bincount(row, minlength=n) for row in draws])

    histories = sample(64)
    contexts = sample(16)
    # Each selected history is crossed with every selected context.
    partial = (histories @ delta.reshape(64, -1)).reshape(4096, 16, 10)
    pooled = np.einsum("ihk,ih->ik", partial, contexts)
    ordered = np.sort(pooled, axis=0) / (64 * 64)
    ci = np.column_stack([_percentile(ordered, q, 40) for q in (1, 39)])
    return delta.sum((0, 1)) / (64 * 64), ci


def check(source, bank, policy, trace, raw, score):
    _, labels, signs = validate(source, bank)
    choice = _routes(bank, signs, trace, raw)
    pred, truth = _actions(policy, signs, labels)
    by, last = _counts(choice, trace["change"], pred, truth)
    effect, ci = _effects(by, last)
    transfer = effect[0] >= 1 and ci[0, 0] > 0 and effect[1] >= -1
    candidate = (
        transfer
        and effect[2] >= 24
        and (effect[3:7] >= 8).all()
        and (ci[2:7, 0] > 0).all()
    )
    expected = {
        "by": by,
        "last": last,
        "hits": by.sum((0, 2)) / (64 * 64),
        "final": last.sum((0, 1)) / (64 * 16),
        "effect": effect,
        "ci": ci,
        "transfer": np.asarray(transfer),
        "candidate": np.asarray(candidate),
    }
    for name, value in expected.items():
        if score[name].shape != value.shape or score[name].dtype != value.dtype:
            raise ValueError(f"Invalid {name} summary")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[name], value, rtol=0, atol=1e-10, equal_nan=False, err_msg=name
            )
        else:
            eq(score[name], value, err_msg=name)
    return {
        "reproduced": np.asarray(True),
        **{k: expected[k] for k in ("effect", "ci", "transfer", "candidate")},
    }


def report():
    return {
        "run": 9285,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9192, 9267, 9271, 9280, 9283, 9284)],
        "layout": "Reconstructed field-level source joins and restoration for both institutions. Recounted answers by context and field and verified crossed history and context intervals.",
    }, check(
        m.focus.old.read(9192),
        m.focus.read(9267),
        m.focus.read(9271),
        m.trial.read(9280),
        m.read(9283),
        m.read(9284),
    )


if __name__ == "__main__":
    m.io.save(m.file(9285, "verify"), *report())
