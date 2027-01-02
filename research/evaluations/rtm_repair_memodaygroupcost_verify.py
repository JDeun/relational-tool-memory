"""R9351. Replay group routing, source-specific predictions and resource costs."""

import numpy as np
import rtm_repair_memodaygroupcost_qwen as m
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal
STAGES = (9323, 9326, 9343, 9345, 9346, 9348, 9349, 9350)
GRID = (24, 6, 5, 3)


def _schema(raw):
    for name, shape, dtype in (
        ("order", GRID[:3], np.int64),
        ("wall", GRID, np.int64),
        ("cpu", GRID, np.int64),
        ("peak", GRID, np.int64),
        ("error", GRID, np.float64),
        ("storage", (24,), np.int64),
        ("group", (24, 32), np.bool_),
        ("prefer", GRID, np.bool_),
        ("sign", (*GRID, 32), np.int8),
        ("scores", (*GRID, 2, 64, 4), np.float32),
        ("pred", (*GRID, 2, 64, 4), np.bool_),
    ):
        v = raw[name]
        if v.shape != shape or v.dtype != dtype or not np.isfinite(v).all():
            raise ValueError(f"Invalid measurement {name}")
    for name in ("wall", "cpu", "storage"):
        if (raw[name] <= 0).any():
            raise ValueError(f"Nonpositive {name}")
    if (raw["peak"] < 0).any() or (raw["error"] < 0).any():
        raise ValueError("Negative peak allocation or absolute error")
    # Signed incidents, packed events, two int64 sums, two masks and two signs.
    history_bytes = 32 * 32 + 4096 * 4 + 2 * 32 * 8 + 2 * 32 + 2 * 32
    eq(raw["storage"], history_bytes)
    rng = np.random.default_rng(934801)
    order = np.stack([rng.permutation(5) for _ in range(24 * 6)])
    eq(raw["order"], order.reshape(GRID[:3]))


def _signs(raw, chosen):
    eq(raw["group"], chosen["group"][:24])
    pref = chosen["prefer"][:24].transpose(0, 2, 1)
    selected = chosen["sign"][:24, :, :, 6].transpose(0, 2, 1, 3)
    eq(raw["prefer"], np.broadcast_to(pref[:, :, None], GRID))
    eq(raw["sign"], np.broadcast_to(selected[:, :, None], (*GRID, 32)))
    eq(selected[:, :, 0], selected[:, :, 2])
    eq(pref[:, :, 0], pref[:, :, 2])
    if not np.isin(selected, (-1, 1)).all():
        raise ValueError("Expected signed source choices")
    return selected.reshape(24, 6, 3, 2, 16).repeat(4, axis=-1)


def _outcomes(model, raw, base, policy, bank, chosen, previous):
    selected = _signs(raw, chosen)
    # The clean R9326 tenants selected opposite endpoints for each slot.
    # Choose whichever tenant saw the requested source, separately for each
    # current tenant. Their new choices may coincide.
    direction = policy["direction"][0]
    eq(direction[0], -direction[1])
    first = selected == direction[0]
    original = policy["scores"][model, 0, [0, 1, 6, 7, 10]]
    eq(original > 0, policy["pred"][model, 0, [0, 1, 6, 7, 10]])
    expected = np.where(
        first[:, :, None, ..., None],
        original[None, None, :, None, 0, None],
        original[None, None, :, None, 1, None],
    )
    scores, pred = raw["scores"], raw["pred"]
    stable = (
        np.max(raw["error"]) <= 1e-4
        and np.max(np.abs(scores - expected)) <= 1e-4
        and np.array_equal(pred, expected > 0)
        and np.array_equal(pred, scores > 0)
        and np.array_equal(scores[:, :, :, 0], scores[:, :, :, 2])
    )

    # Neither the false reply nor its repair changes the evaluation target.
    truth = bank["truth"][:24].reshape(24, 6, 2, 16).repeat(4, axis=-1)
    if not np.isin(truth, (-1, 1)).all():
        raise ValueError("Expected signed current truth")
    labels = m.transfer.focus.labels(base["index"])
    target = np.where(truth[..., None] > 0, labels[..., 0], labels[..., 1])
    hits = (pred == target[:, :, None, None]).sum((-3, -2, -1), dtype=np.int64)
    reference = previous["hits"][:24, :, :, 6, model, :]
    eq(hits, reference[..., [0, 1, 2, 3, 6]].transpose(0, 2, 3, 1))
    return hits, stable


def _summary(raw, hits, stable, freq):
    # A bootstrap draw includes every world and phase of a history.
    correct = hits.sum((1, 3))
    elapsed = raw["wall"].sum((1, 3))

    def ratios(count, ns):
        ns = ns.astype(np.float64)
        return (count[..., :1] * ns[..., 2:]) / (count[..., 2:] * ns[..., :1])

    total, wall = correct.sum(0), elapsed.sum(0)
    samples = ratios(freq @ correct, freq @ elapsed)
    ordered = np.sort(samples, axis=0)
    ci = np.column_stack([_percentile(ordered, q, 40) for q in (1, 39)])
    superior = (
        stable
        and total[0] > total[1]
        and (total[0] >= total[2:]).all()
        and (ci[:, 0] > 1).all()
    )
    calls = raw["wall"].transpose(0, 1, 3, 2).reshape(-1, 5)
    return {
        "hits": hits,
        "stable": stable,
        "superior": superior,
        "meanUs": wall / (1000 * len(calls)),
        "cpuUs": raw["cpu"].sum((0, 1, 3)) / (1000 * len(calls)),
        "p95Us": _percentile(np.sort(calls, axis=0), 19, 20) / 1000,
        "peakBytes": raw["peak"].max((0, 1, 3)),
        "rate": 1e9 * total / wall,
        "ratio": ratios(total, wall),
        "ci": ci,
    }


def check(base, policy, bank, chosen, previous, qraw, graw, score):
    eq(m.ARMS, ("shared", "off", "direct", "post", "hz"))
    draws = np.random.default_rng(935001).integers(24, size=(4096, 24))
    freq = np.stack([np.bincount(d, minlength=24) for d in draws])
    results = []
    for model, raw in enumerate((qraw, graw)):
        _schema(raw)
        hits, stable = _outcomes(model, raw, base, policy, bank, chosen, previous)
        results.append(_summary(raw, hits, stable, freq))
    eq(qraw["storage"], graw["storage"])
    if set(score) != set(results[0]):
        raise ValueError("Unexpected group-cost summary fields")
    for key, actual in score.items():
        expected = np.stack([result[key] for result in results])
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(f"Unexpected summary layout for {key}")
        if actual.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, rtol=1e-12, atol=1e-10, equal_nan=False, err_msg=key
            )
        else:
            eq(actual, expected, err_msg=key)
    return {
        "reproduced": np.asarray(True),
        "stable": score["stable"],
        "superior": score["superior"],
    }


def report():
    return {
        "run": 9351,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in STAGES],
        "layout": "Rebuilt source decisions from R9345, selected frozen endpoint scores, compared current targets with R9346 and verified clocks and paired history ratios for each backbone.",
    }, check(
        m.transfer.read(9323),
        m.transfer.read(9326),
        *(m.compete.read(n) for n in (9343, 9345, 9346)),
        *(m.read(n) for n in (9348, 9349, 9350)),
    )


if __name__ == "__main__":
    m.io.save(m.file(9351, "verify"), *report())
