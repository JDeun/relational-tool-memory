"""R9205. Audit mean and difference readers and replay decisions on actual site maps."""

import numpy as np
import rtm_repair_memodaycontrastread_fit as f
from rtm_repair_memodaylater_verify import _capture, _join, _paired, first, second
from rtm_repair_memodayquerysign_normal import _certify

eq = np.testing.assert_array_equal


def _features(panel):
    for depth in (20, 18):
        a, b = panel[f"h{depth}"].astype(float)
        yield f"pair{depth}Mean", (a + b) / 2
        yield f"pair{depth}Diff", (a - b) / 2
    yield "outsideMean", panel["z20"].astype(float)
    yield "outsideDiff", (panel["a"].astype(float) - panel["b"].astype(float)) / 2


def _heads(bank, train, heads):
    labels = bank["labels"].astype(float)
    if labels.shape != (64, 4, 2) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected two binary training labels per report pair")
    a, b = labels.transpose(2, 0, 1)
    for name, x in _features(train):
        target = a + b - 1 if name.endswith("Mean") else a - b
        for lang in (0, 1):
            _certify(
                heads,
                name,
                lang,
                x[lang::2].reshape(128, 1024),
                target[lang::2].ravel(),
                mass=1.0,
            )


def _responses(heads, raw, old, signs, policy):
    # Apply the fitted readers as affine maps, folding in normalization.
    parts = {}
    for name, x in _features(raw):
        w = heads[name + "_w"] / heads[name + "_sd"]
        bias = heads[name + "_bias"] - (heads[name + "_loc"] * w).sum(-1)
        scores = np.empty((64, 4))
        for lang in (0, 1):
            scores[lang::2] = x[lang::2] @ w[lang] + bias[lang]
        parts[name] = scores
    eq(old["direction"], signs)
    eq(policy["direction"], signs)
    paired = [
        parts[key + "Mean"] + signs[..., None] * parts[key + "Diff"]
        for key in ("pair20", "pair18", "outside")
    ]
    common = np.broadcast_to(parts["pair20Mean"], paired[0].shape)
    values = np.stack(
        [*paired, common, *(old["scores"][:, j] for j in (0, 3, 5))], axis=1
    )
    if values.shape != (3, 7, 2, 64, 4) or not np.isfinite(values).all():
        raise ValueError("Expected seven finite score arrays across all phases")
    np.testing.assert_allclose(
        policy["scores"], values, rtol=0, atol=1e-9, equal_nan=False
    )
    eq(policy["scores"][0], policy["scores"][2])
    eq(policy["pred"], policy["scores"] > 0)
    eq(policy["pred"], values > 0)
    return values > 0


def _intervals(observations, seed):
    # Rows are policy sums or equally weighted history contributions.
    n = len(observations)
    draws = np.random.default_rng(seed).integers(n, size=(4096, n))
    weights = np.stack([np.bincount(row, minlength=n) for row in draws])
    ordered = np.sort(weights @ observations, axis=0)
    limits = []
    for q in (1, 39):
        i, r = divmod((len(ordered) - 1) * q, 40)
        limits.append(((40 - r) * ordered[i] + r * ordered[i + 1]) / 40)
    return np.column_stack(limits)


def _site_hits(pred, target):
    return (pred == target).reshape(7, 2, 32, 8).sum((1, 3), dtype=np.int64)


def _replay(log, pred, target):
    actual = log["change"]
    action = log["decision"]
    weight = log["weight"].astype(np.int64)
    if (
        actual.shape != (64, 4, 64, 32)
        or action.shape != (64, 4, 64, 5, 32)
        or weight.shape != (64, 32)
        or log["weight"].dtype.kind not in "iu"
        or not np.isin(actual, (0, 1)).all()
        or not np.isin(action, (0, 1)).all()
        or not np.isin(weight, (1, 9)).all()
        or np.any(weight.sum(axis=1) != 64)
    ):
        raise ValueError("Invalid R9189 demand, site maps or decisions")
    # For each possible actual and inferred sign, swap the tenant targets
    # and responses independently. Agreeing report pairs keep their targets.
    selected = action[..., [0, 2, 4], :]
    guessed = np.concatenate((np.zeros_like(selected[..., :1, :]), selected), axis=-2)
    count = np.zeros((64, 4, 4, 7), dtype=np.int64)
    for change, choice in np.ndindex(2, 2):
        truth = target[::-1] if change else target
        result = pred[:, ::-1] if choice else pred
        hits = _site_hits(result, truth)
        maps = ((actual[..., None, :] == change) & (guessed == choice)).sum(axis=2)
        count += (maps * weight[:, None, None, :]) @ hits.T
    # Average the 64 maps in each history, scaling 64 demand units to 32 sites.
    per_history = count.transpose(0, 1, 3, 2) / 128
    main = per_history[:, :3].mean(axis=1)
    primary = main.mean(axis=0)
    exceptions = per_history[:, 3].mean(axis=0)
    gains = main[..., 2] - main[..., 1]
    ci = _intervals(gains / len(gains), 920402)
    probe = (gains.mean(0) >= 1) & (ci[:, 0] > 0)
    return primary, exceptions, ci, probe


def validate(log, bank, train, raw, old, heads, policy, score):
    words = np.asarray(first + second).reshape(64, 8)
    eq(bank["questions"], words[:, 1])
    bits = np.tile([1, 0, 1, 0], (64, 1))
    labels = _paired(919202, words[:, 2:6], bits, bank["reports"])
    signs = _join(bank)
    if not _capture(train, signs) or not _capture(raw, signs):
        raise ValueError("Source panel failed its marker or replay checks")
    _heads(bank, train, heads)
    pred = _responses(heads, raw, old, signs, policy)
    # Even under damaged evidence, the target stays on the clean assignment.
    target = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    conflict = labels[..., 0] != labels[..., 1]
    pair = (pred == target).sum(axis=2)
    hits = pair.sum(axis=(-2, -1))
    agree = pair[0][:, ~conflict].sum(axis=1)
    both = ((pair[0] == 2) & conflict).sum(axis=(1, 2))
    changes = pred[0, :, 0] != pred[0, :, 1]
    different = (changes & conflict).sum(axis=(1, 2))
    eq(hits[0], agree + 2 * both + 128 - different)
    known = _site_hits(pred[0], target)
    swapped = _site_hits(pred[0, :, ::-1], target)
    limit = 2 * changes.reshape(7, 32, 8).sum(axis=2)
    if np.any(np.abs(known - swapped) > limit):
        raise ValueError("Effect exceeded the site-level action change bound")
    # Check the actual damage schedule against the same clean and swapped rows.
    eq(known.sum(axis=1), hits[0])
    changed = signs[1, 0, ::2] != signs[0, 0, ::2]
    eq(np.where(changed, swapped, known).sum(axis=1), hits[1])
    ci = _intervals((known[0] - known).T, 920401)
    primary, exceptions, probe_ci, probe = _replay(log, pred[0], target)
    for key, value in (
        ("hits", hits),
        ("agree", agree),
        ("both", both),
        ("different", different),
        ("known", known),
        ("swapped", swapped),
        ("limit", limit),
    ):
        eq(score[key], value)
    for key, value in (
        ("ci", ci),
        ("primary", primary),
        ("exceptions", exceptions),
        ("probeCI", probe_ci),
    ):
        np.testing.assert_allclose(
            score[key], value, atol=1e-10, rtol=0, equal_nan=False, err_msg=key
        )
    gains = hits[0, 0] - hits[0]
    controls = [3, 4]
    direct = [2, 5, 6]
    useful = (
        different[0] >= 64
        and both[0] >= 80
        and np.all(gains[controls] >= 24)
        and np.all(ci[controls, 0] > 0)
        and np.all(agree[0] >= agree[controls] - 4)
    )
    unique = useful and np.all(gains[direct] >= 8) and np.all(ci[direct, 0] > 0)
    flags = {"useful": np.asarray(useful), "unique": np.asarray(unique), "probe": probe}
    for name, flag in flags.items():
        if score[name].shape != flag.shape or score[name].dtype.kind != "b":
            raise ValueError(f"Invalid boolean decision {name}")
        eq(score[name], flag)
    return {"reproduced": np.asarray(True), **flags}


def report():
    stages = (9189, 9192, 9193, 9195, 9196, 9202, 9203, 9204)
    return {
        "run": 9205,
        "registration": f.REG,
        "sources": [f.d.PINS[n] for n in stages],
        "layout": "Checked twelve language-specific ridge fits, original and repaired scores, tenant swaps, site bounds and policy- and history-paired intervals.",
    }, validate(
        f.b.read(9189),
        f.d.read(9192),
        f.d.read(9193),
        f.d.read(9195),
        f.d.read(9196),
        f.read(9202),
        f.read(9203),
        f.read(9204),
    )


if __name__ == "__main__":
    f.io.save(f.file(9205, "verify"), *report())
