"""R9566. Independently audit fixed-weight ablations and all three paired tests."""

import numpy as np
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywriter_data as writer
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_audit import project
from rtm_repair_memodaytwinnative_audit import close, decisions, eq, intervals

FULL = (0, 4, 6)
REMOVED = (1, 5, 7)


def without_u(raw, training, head):
    """The direct no-U score is linear in signed trust for fixed endpoints."""
    lang = np.arange(64) % 2
    left, right = raw["x"].astype(float)
    loc, sd = (head["avgX_" + key][lang, None] for key in ("loc", "sd"))
    delta = (left - right) / (2 * sd)
    center = ((left + right) / 2 - loc) / sd
    levels = np.linspace(-1, 1, 9)[:, None, None]
    scores = []
    for arm, field in enumerate(("x", "z"), start=1):
        name = "avg" + field.upper()
        a, b, v = (training[key][arm].astype(float) for key in "ABV")
        active = np.tanh(delta @ a) * (1 + np.tanh((center @ b) / 2))
        # The standard deviation multiplier cancels the output normalization.
        residual = ((active @ v) * head[name + "_w"][lang, None]).sum(-1)
        first, second = project(raw[field].astype(float), head, name)
        slope = (first - second) / 2 + residual.reshape(16, 16)
        scores.append((first + second) / 2 + levels * slope)
    return np.stack(scores)


def surfaces(compact, original, reference, sealed):
    """Verify provenance separately from numerical and intervention validity."""
    eq(compact.shape, (8, 9, 16, 16))
    eq(compact.dtype, np.float32)
    eq(reference.shape, (5, 9, 16, 16))
    eq(original.shape, (10, 9, 16, 16))
    eq(sealed.shape, original.shape)
    if not all(np.isfinite(x).all() for x in (compact, original, reference, sealed)):
        raise ValueError("Nonfinite ablation score")
    eq(sealed[[0, 4, 6, 8, 9]], original[[0, 3, 4, 8, 9]])
    eq(sealed[[1, 2, 3, 5, 7]], compact[[1, 2, 3, 5, 7]])
    expected = np.empty(compact.shape)
    expected[[0, 4, 6]] = original[[0, 3, 4]]
    expected[[1, 2, 3, 5, 7]] = reference
    err = np.max(np.abs(compact - expected), axis=(1, 2, 3))
    flips = ((compact > 0) != (expected > 0)).sum((1, 2, 3))
    endpoints = np.array_equal(
        compact[list(FULL)][:, [0, 8]], compact[list(REMOVED)][:, [0, 8]]
    )
    neutral = (compact[:4, 4] == compact[0, 4]).all()
    valid = bool(endpoints and neutral and not flips.any() and err.max() <= 1e-4)
    return err, flips, valid


def check_pairs(s):
    """Apply the paired bootstrap once to the three within-path differences."""
    mean = s["mean"][:, 0]
    diff = mean[..., FULL] - mean[..., REMOVED]
    eq(s["diff"], diff[:, 0])
    eq(s["shared"], diff[:, 1])
    rng = np.random.default_rng(946101)
    hist, scenarios = [
        np.stack(
            [np.bincount(row, minlength=n) for row in rng.integers(n, size=(4096, n))]
        ).astype(float)
        for n in (512, 16)
    ]
    ctx = s["context"][:, 0, 0]
    bounds = np.empty((2, 3, 2))
    for j, (full, removed) in enumerate(zip(FULL, REMOVED, strict=True)):
        estimates = hist @ (ctx[:, full] - ctx[:, removed])
        draws = (estimates * scenarios).sum(-1) / 512
        bounds[:, j] = np.percentile(draws, [2.5, 97.5], axis=1).T
    close(s["bounds"], bounds)
    close(s["bounds"][:, 0], s["ci"][:, 0, 0, 1])
    passes = (diff[:, 0] >= 1) & (bounds[..., 0] > 0) & (diff[:, 1] >= -1)
    eq(s["useful"], passes & s["restored"])


def report():
    import rtm_repair_memodayweakwrite_qwen as m

    original = writer.read(9557)["scores"]
    hooks = writer.read(9559)["hooks"]
    score, s = m.read(9564)["scores"], m.read(9565)
    eq(score.shape, (2, 10, 9, 16, 16))
    eq(hooks.shape, (2,))
    reader = pair.read(9486)
    errors, flips, passed = [], [], []
    for i, width in enumerate((1024, 1536)):
        head = heads(reader, i)
        reduced = m.read(9562 + i)
        moved = reduced["moved"]
        eq(moved.shape, (3, 9, 64, 4, width))
        eq(moved.dtype, np.float32)
        raw = writer.read(9555 + i)
        direct = without_u(raw, writer.read(9553 + i), head)
        reference = np.concatenate((project(moved, head, "avgZ"), direct))
        error, changes, ok = surfaces(
            reduced["scores"], original[i], reference, score[i]
        )
        errors.append(error)
        flips.append(changes)
        passed.append(ok and (moved[:, 4] == moved[0, 4]).all())
    valid = hooks & np.asarray(passed)
    bank = writer.read(9551)
    decisions(writer.read(9550)["index"], bank, bank, score, s)
    intervals(s)
    check_pairs(s)
    return {
        "run": 9566,
        "registration": m.REG,
        "sources": [
            m.PINS[n]
            for n in (9486, 9550, 9551, *range(9553, 9558), 9559, *range(9562, 9566))
        ],
        "layout": "Original physical scores and FP64 ablation scores vs compact, endpoint/neutral and hook checks, paired intervals and masked decisions. Useful columns are internal, direct X and direct Z.",
    }, {
        "reproduced": np.asarray(True),
        "valid": valid,
        "useful": s["useful"] & valid[:, None],
        "scoreError": np.asarray(errors),
        "flips": np.asarray(flips),
    }


if __name__ == "__main__":
    import rtm_repair_memodayweakwrite_qwen as m

    m.io.save(m.file(9566, "verify"), *report())
