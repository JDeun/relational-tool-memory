"""R9201. Reconstruct each revision query and audit timing at policy level."""

import numpy as np
import rtm_repair_memodayrevisioncost_measure as m
from rtm_repair_memodaylater_verify import _join, _paired, first, second

eq = np.testing.assert_array_equal


def _queries(bank, policy):
    """Recover source labels independently and retain the first tenant's clean truth."""
    words = np.asarray(first + second).reshape(64, 8)
    eq(bank["questions"], words[:, 1])
    bits = np.tile([1, 0, 1, 0], (64, 1))
    labels = _paired(919202, words[:, 2:6], bits, bank["reports"])
    conflict = labels[..., 0] != labels[..., 1]
    signs = _join(bank)
    eq(policy["direction"], signs)
    eq(policy["pred"], policy["scores"] > 0)
    eq(policy["scores"][0], policy["scores"][2])
    changed = signs[0, 0] != signs[1, 0]
    eq(changed[::2], changed[1::2])
    selected = []
    rng = np.random.default_rng(919901)
    for start in (0, 16):
        ids = np.flatnonzero(changed[2 * start : 2 * (start + 16) : 2]) + start
        if len(ids) != 8:
            raise ValueError("Expected eight damaged policies per domain")
        for i, policy_id in enumerate(rng.permutation(ids)):
            slot = 2 * policy_id + i % 2
            options = np.flatnonzero(conflict[slot] == bool((i // 2) % 2))
            selected.append((slot, rng.choice(options)))
    slots, pairs = np.asarray(selected).T
    use_b = (signs[0, 0, slots] < 0).astype(int)
    target = labels[slots, pairs, use_b]
    expected = np.empty((16, 4, 4), bool)
    for arm, source in enumerate((0, 0, 5, 3)):
        for request, phase in enumerate((0, 0, 1, 2)):
            expected[:, arm, request] = policy["pred"][phase, source, 0, slots, pairs]
    return slots, pairs, target, expected


def _validate(raw, slots, pairs):
    eq(raw["slots"], slots)
    eq(raw["pairs"], pairs)
    eq(raw["order"], (np.arange(16)[:, None] + [0, 1, 3, 2]) % 4)
    for name in ("slots", "pairs", "order"):
        if raw[name].dtype.kind not in "iu":
            raise ValueError(f"Noninteger {name}")
    for key in ("wall", "cpu"):
        ns = raw[key]
        if ns.dtype != np.int64 or ns.shape != (16, 4, 4, 3):
            raise ValueError(f"Invalid {key} timer array")
        # The repeated clean request has no setup. It still copies and reads.
        eq(ns[..., 1, 0], 0)
        if np.any(ns[..., [0, 2, 3], 0] <= 0) or np.any(ns[..., 1:] <= 0):
            raise ValueError("Missing setup, revision, copy or response duration")
    tokens = raw["tokens"]
    if (
        tokens.shape != (16, 4, 2)
        or tokens.dtype.kind not in "iu"
        or np.any(tokens <= 0)
    ):
        raise ValueError("Invalid prefix or suffix length")
    eq(tokens, np.broadcast_to(tokens[:, :1], tokens.shape))
    sizes = raw["bytes"]
    if (
        sizes.shape != (16, 4, 3)
        or sizes.dtype != np.int64
        or np.any(sizes < 0)
        or np.any(sizes[..., [0, 2]] == 0)
        or np.any(sizes[:, 1, 1] == 0)
    ):
        raise ValueError("Missing cache, partial-replay state or reader memory")
    scores = raw["scores"]
    if (
        scores.shape != (16, 4, 4)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite scores for all timed decisions")


def _intervals(wall, correct):
    # Never split the four requests or the four alternatives for one policy.
    draws = np.random.default_rng(919902).integers(16, size=(4096, 16))
    weights = np.stack([np.bincount(sample, minlength=16) for sample in draws])
    revisions = weights @ wall[:, :2, 3]
    saving = 1 - revisions[:, 1] / revisions[:, 0]
    elapsed = weights @ wall[:, 1:].sum(axis=-1)
    hits = weights @ correct[:, 1:].sum(axis=-1)
    rates = 1e9 * hits / elapsed
    measurements = np.column_stack((saving, rates[:, :1] - rates[:, 1:]))
    ordered = np.sort(measurements, axis=0)
    bounds = []
    for q in (1, 39):
        i, r = divmod(q * (len(ordered) - 1), 40)
        bounds.append(((40 - r) * ordered[i] + r * ordered[i + 1]) / 40)
    return np.column_stack(bounds)


def check(bank, policy, raw, score):
    slots, pairs, target, reference = _queries(bank, policy)
    _validate(raw, slots, pairs)
    pred = raw["scores"] > 0
    correct = pred == target[:, None, None]
    hits = correct.sum(axis=0)
    wall = raw["wall"].sum(axis=-1)
    total = wall.sum(axis=0) / 1e9
    cpu = raw["cpu"].sum(axis=(0, 3)) / 1e9
    rate = hits.sum(axis=1) / total.sum(axis=1)
    gap = rate[1] - rate[2:]
    retained = raw["bytes"].sum(axis=-1)
    memory = retained[:, 1].sum() / retained[:, 0].sum()
    saving = 1 - wall[:, 1, 3].sum() / wall[:, 0, 3].sum()
    ci = _intervals(wall, correct)
    eq(score["hits"], hits)
    eq(score["bytes"], retained.max(axis=0))
    for key, expected in (
        ("total", total),
        ("cpu", cpu),
        ("rate", rate),
        ("gap", gap),
        ("memory", memory),
        ("saving", saving),
        ("ci", ci),
    ):
        if score[key].shape != np.shape(expected) or score[key].dtype.kind != "f":
            raise ValueError(f"Invalid {key} summary")
        np.testing.assert_allclose(
            score[key], expected, atol=1e-10, rtol=1e-12, equal_nan=False, err_msg=key
        )
    scores = raw["scores"]
    stable = (
        np.array_equal(pred, reference)
        and np.array_equal(scores[..., 0], scores[..., 3])
        and np.max(np.abs(scores[:, 0] - scores[:, 1])) <= 1e-4
    )
    improved = stable and saving >= 0.2 and ci[0, 0] > 0 and memory <= 1.15
    efficient = stable and np.all(rate[1] >= 1.05 * rate[2:]) and np.all(ci[1:, 0] > 0)
    flags = {"stable": stable, "improved": improved, "efficient": efficient}
    for name, value in flags.items():
        if score[name].shape != () or score[name].dtype.kind != "b":
            raise ValueError(f"Expected a scalar boolean {name}")
        eq(score[name], value)
    return {
        "reproduced": np.asarray(True),
        "ci": ci,
        **{name: np.asarray(value) for name, value in flags.items()},
    }


def report():
    return {
        "run": 9201,
        "registration": m.REG,
        "sources": [m.d.PINS[n] for n in (9192, 9196, 9199, 9200)],
        "layout": "Checked source pairs, clean truth, fixed and restored decisions, revision time, total throughput, retained bytes and policy-paired resampling.",
    }, check(m.d.read(9192), m.d.read(9196), m.read(9199), m.read(9200))


if __name__ == "__main__":
    m.io.save(m.file(9201, "verify"), *report())
