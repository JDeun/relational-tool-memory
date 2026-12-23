"""R9309. Audit full-state reuse, changing report pairs and eight-stage costs."""

import numpy as np
import rtm_repair_memodayreusefull_measure as m
from rtm_repair_memodayfocuspair_panel import _direction, _labels
from rtm_repair_memodayfocuspair_verify import _capture, _decisions
from rtm_repair_memodaylater_verify import _read
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal
PHASE = (0, 0, 1, 2, 0, 1, 2, 0)
NEW = (False, False, False, False, True, True, True, False)
READERS = [0, 1, 6, 7]


def _schema(raw):
    timers = (24, 8, 8)
    for key in ("wall", "cpu", "peak", "retained", "metadata", "rebuild"):
        a = raw[key]
        if a.shape != timers or a.dtype != np.int64 or (a < 0).any():
            raise ValueError(f"Invalid resource record {key}")
    if (raw["wall"] == 0).any() or (raw["cpu"] == 0).any():
        raise ValueError("Missing elapsed or process durations")
    for key, size, dtype in (
        ("order", (24, 8), np.int64),
        ("index", (2, 64, 4, 2), np.int64),
        ("direction", (8, 2, 64), np.int8),
        ("scores", (*timers, 2, 64, 4), np.float32),
        ("pred", (*timers, 2, 64, 4), np.bool_),
        ("stateError", (8, 8), np.float64),
        ("newState", (4, 2, 64, 4, 1024), np.float32),
    ):
        a = raw[key]
        if a.shape != size or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"Invalid measurement {key}")
    if (raw["stateError"] < 0).any():
        raise ValueError("Negative maximum absolute error")
    rng = np.random.default_rng(930702)
    eq(raw["order"], np.stack([rng.permutation(8) for _ in range(24)]))
    eq(raw["pred"], raw["scores"] > 0)


def _storage(raw):
    # Count dirty contexts by comparing actual adjacent requests. Direct
    # paths retain unique reports independently of how edges are paired.
    rebuild = np.zeros((8, 8), int)
    rebuild[:4] = 16
    rebuild[:, 0] = 16
    for t in range(1, 8):
        old, new = raw["index"][[int(NEW[t - 1]), int(NEW[t])]]
        rebuild[4:6, t] = (old != new).reshape(16, -1).any(1).sum()
    eq(raw["rebuild"], np.broadcast_to(rebuild, raw["rebuild"].shape))
    retained = np.array([0, 0, 0, 0, 512, 256, 256, 256]) * (1024 + 1) * 4
    metadata = np.array([0, 0, 0, 0, 1, 1, 0, 0]) * raw["index"][0].nbytes
    for key, value in (("retained", retained), ("metadata", metadata)):
        eq(raw[key], np.broadcast_to(value[:, None], raw[key].shape))
    return raw["retained"].max() <= 512 * 1025 * 4 and raw["metadata"].max() <= 4096


def _targets(bank, signs, raw):
    original = bank["index"]
    labels = _labels(original, 926702)
    eq(raw["index"][0], original)
    contexts = np.random.default_rng(930701).permutation(16)[:4]
    changed = np.isin(np.arange(64) // 4, contexts)
    new = original.copy()
    new[changed] = np.array([1, 0, 2, 3])[original[changed]]
    eq(raw["index"][1], new)
    eq(raw["direction"], signs[list(PHASE)])
    diagonal = (new[..., 0] ^ new[..., 1]) == 3
    eq(diagonal.sum(1), 2 * changed)
    # In report order YY, YN, NY, NN the two questions read separate bits.
    q = np.arange(64) // 2 % 2
    facts = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
    fresh = facts[new, q[:, None, None]]

    # Even during a corrupted stage the target follows the clean relation.
    def clean(y):
        return np.where(signs[0, ..., None] > 0, y[..., 0], y[..., 1])

    answers = np.stack([clean(labels), clean(fresh)])
    return answers[np.asarray(NEW, int)], changed


def _new_reference(panel, heads, raw, changed, signs):
    states = raw["newState"]
    reference = np.empty((4, 2, 64, 4), float)
    for j, key in enumerate(("shared", "shared", "direct", "post")):
        for tenant in (0, 1):
            reference[j, tenant] = _read(heads, key, states[j, tenant])
    # Under re-pairing, a direct output is still the original state of
    # the selected unique report. Check these on all 256 addresses.
    before, after = raw["index"]
    select = np.where(signs[0, ..., None] > 0, after[..., 0], after[..., 1])
    row = np.arange(64)[:, None]
    stable = True
    for j, key in ((2, "x"), (3, "z")):
        table = np.empty_like(panel[key][0])
        for source in range(2):
            table[row, before[..., source]] = panel[key][source]
        direct = table[row, select]
        stable &= np.max(np.abs(states[j] - direct)) <= 1e-4
    shared = np.where(signs[0, ..., None, None] > 0, panel["h"][0], panel["h"][1])
    for actual, original in (
        (states[0], shared),
        (states[1], np.broadcast_to(panel["off"], shared.shape)),
    ):
        stable &= np.max(np.abs(actual[:, ~changed] - original[:, ~changed])) <= 1e-4
    stable &= np.array_equal(states[1, 0], states[1, 1])
    return reference, stable


def _quality(bank, heads, panel, policy, raw):
    signs = _direction(bank)
    if not _capture(panel, bank["index"], signs):
        raise ValueError("Original model diagnostics failed")
    _decisions(panel, heads, signs, policy)
    targets, changed = _targets(bank, signs, raw)
    reference, stable = _new_reference(panel, heads, raw, changed, signs)
    stable &= (raw["stateError"] <= 1e-4).all()
    scores = raw["scores"]
    pred = raw["pred"]
    for t, phase in enumerate(PHASE):
        if NEW[t]:
            flip = (signs[phase] != signs[0])[..., None]
            expected = np.where(flip, reference[:, ::-1], reference)
        else:
            expected = policy["scores"][phase, READERS]
        for offset in (0, 4):
            arm = slice(offset, offset + 4)
            stable &= np.max(np.abs(scores[:, arm, t] - expected)) <= 1e-4
            stable &= (pred[:, arm, t] == (expected > 0)).all()
    stable &= np.max(np.abs(scores[:, :4] - scores[:, 4:])) <= 1e-4
    stable &= np.array_equal(pred[:, :4], pred[:, 4:])
    stable &= (pred == pred[0]).all()
    for before, after in ((0, 1), (0, 3), (0, 7), (4, 6)):
        stable &= np.array_equal(scores[:, :, before], scores[:, :, after])
    hits = (pred[0] == targets).sum(axis=(2, 3, 4))
    return hits, stable


def _cost(raw, hits, stable):
    wall = raw["wall"]
    cycles = wall.sum(2)
    elapsed = cycles.sum(0)
    correct = hits.sum(1)
    draws = np.random.default_rng(930801).integers(24, size=(4096, 24))
    multiplicity = np.stack([np.bincount(row, minlength=24) for row in draws])
    # Pool full eight-stage elapsed totals within each paired draw.
    pooled = np.vstack([elapsed, multiplicity @ cycles])
    saving = (pooled[:, 0] - pooled[:, 4]) / pooled[:, 0]
    ratios = (pooled[:, 6:].astype(float) * correct[4]) / (
        pooled[:, 4, None] * correct[6:]
    )
    sample = np.column_stack((saving, ratios))
    ordered = np.sort(sample[1:], axis=0)
    ci = np.column_stack([_percentile(ordered, q, 40) for q in (1, 39)])
    reduced = stable and 5 * elapsed[4] <= 4 * elapsed[0] and ci[0, 0] > 0
    superior = stable and (correct[4] >= correct[6:]).all() and (ci[1:, 0] > 1).all()
    return {
        "hits": hits,
        "meanMs": wall.sum(0) / 24e6,
        "p95Ms": _percentile(np.sort(wall, axis=0), 19, 20) / 1e6,
        "cpuMs": raw["cpu"].sum(0) / 24e6,
        "peakBytes": raw["peak"].max(0),
        "totalMs": elapsed / 24e6,
        "rate": correct * 24e9 / elapsed,
        "effect": sample[0],
        "ci": ci,
        "stable": np.asarray(stable),
        "reduced": np.asarray(reduced),
        "superior": np.asarray(superior),
    }


def check(bank, heads, panel, policy, raw, score):
    _schema(raw)
    storage = _storage(raw)
    hits, stable = _quality(bank, heads, panel, policy, raw)
    expected = _cost(raw, hits, stable and storage)
    for name, value in expected.items():
        actual = score[name]
        if actual.shape != value.shape or actual.dtype != value.dtype:
            raise ValueError(f"Unexpected {name} summary")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, value, rtol=1e-12, atol=1e-12, equal_nan=False, err_msg=name
            )
        else:
            eq(actual, value, err_msg=name)
    return {
        "reproduced": np.asarray(True),
        **{k: expected[k] for k in ("effect", "ci", "stable", "reduced", "superior")},
    }


def report():
    return {
        "run": 9309,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9269, 9270, 9271, 9307, 9308)],
        "layout": "Checked both report topologies, reconstructed clean labels and joins, verified reuse budgets and reader states against the original panel, and recomputed eight-stage performance and paired intervals.",
    }, check(
        m.focus.read(9267),
        m.focus.read(9269),
        m.focus.read(9270),
        m.focus.read(9271),
        m.read(9307),
        m.read(9308),
    )


if __name__ == "__main__":
    m.io.save(m.file(9309, "verify"), *report())
