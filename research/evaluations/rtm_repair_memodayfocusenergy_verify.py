"""R9303. Reconstruct long GB10 energy intervals and verify reader fidelity."""

import numpy as np
import rtm_repair_memodayfocusenergy_measure as m

eq = np.testing.assert_array_equal


def _intervals(raw):
    for key, shape, dtype in (
        ("order", (4, 5), np.int64),
        ("repeats", (5,), np.int64),
        ("counter", (4, 5, 2), np.int64),
        ("wall", (4, 5), np.int64),
        ("scores", (4, 5, 2, 64, 4), np.float32),
        ("pred", (4, 5, 2, 64, 4), np.bool_),
    ):
        if raw[key].shape != shape or raw[key].dtype != dtype:
            raise ValueError(f"Invalid extended measurement {key}")
    eq(raw["repeats"], [65536, 65536, 4096, 4096, 4096])
    if (raw["wall"] <= 0).any() or not np.isfinite(raw["scores"]).all():
        raise ValueError("Expected positive nanosecond durations and finite readouts")
    eq(raw["pred"], raw["scores"] > 0)

    # Walk in physical execution order. Exclude counter advances between runs
    # from their measured energy while still checking continuity across rounds.
    rng = np.random.default_rng(930101)
    previous = 0
    energy = np.empty((4, 5), np.int64)
    for i, order in enumerate(raw["order"]):
        eq(order, rng.permutation(5))
        for j in order:
            start, stop = map(int, raw["counter"][i, j])
            if start < previous or stop < start:
                raise ValueError("Negative or decreasing cumulative energy counter")
            energy[i, j] = stop - start
            previous = stop
    return energy


def _summary(policy, prior, raw):
    energy = _intervals(raw)
    # R9298 paths 2, 4, 3, 7 and 8. Both full-state layouts use the shared head.
    eq(m.PATHS, (2, 4, 3, 7, 8))
    paths = ("direct", "concat", "post", "shared", "shared")
    arms = [m.focus.ARMS.index(name) for name in paths]
    eq(arms, [6, 8, 7, 0, 0])
    hits = prior["hits"][0, arms]
    if (
        hits.shape != (5,)
        or hits.dtype != np.int64
        or not ((hits > 0) & (hits <= 512)).all()
    ):
        raise ValueError("Expected original hit counts per 512 decisions")
    errors = np.zeros(5, dtype=np.float64)
    valid = np.ones(5, dtype=bool)
    batch = np.zeros(5, dtype=np.float64)
    per_hit = np.zeros(5, dtype=np.float64)
    span = np.zeros((5, 2), dtype=np.float64)
    for j, arm in enumerate(arms):
        reference = policy["scores"][0, arm]
        target = policy["pred"][0, arm]
        if reference.shape != (2, 64, 4) or not np.isfinite(reference).all():
            raise ValueError("Invalid source scores")
        eq(target, reference > 0)
        for i in range(4):
            error = np.max(np.abs(raw["scores"][i, j].astype(float) - reference))
            errors[j] = max(errors[j], error)
            valid[j] &= (
                raw["wall"][i, j] >= 2_000_000_000
                and energy[i, j] > 0
                and error <= 1e-4
                and np.array_equal(raw["pred"][i, j], target)
            )
        if valid[j]:
            repeats = int(raw["repeats"][j])
            correct = repeats * int(hits[j])
            readings = [int(value) for value in energy[:, j]]
            batch[j] = sum(readings) / (4 * repeats)
            per_hit[j] = sum(readings) / (4 * correct)
            span[j] = min(readings) / correct, max(readings) / correct

    # The separate original-block control is outside this four-way ordering.
    consistent = all(
        valid[direct] and valid[internal] and span[direct, 1] < span[internal, 0]
        for direct in (0, 1)
        for internal in (3, 4)
    )
    return {
        "hits": hits,
        "maxError": errors,
        "valid": valid,
        "batchMj": batch,
        "energyMj": per_hit,
        "span": span,
        "consistent": np.asarray(consistent),
    }


def check(policy, prior, raw, score):
    expected = _summary(policy, prior, raw)
    for key, value in expected.items():
        actual = score[key]
        if actual.shape != value.shape or actual.dtype != value.dtype:
            raise ValueError(f"Invalid energy summary {key}")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, value, rtol=1e-12, atol=0, equal_nan=False, err_msg=key
            )
        else:
            eq(actual, value, err_msg=key)
    return {"reproduced": np.asarray(True), **expected}


def report():
    return {
        "run": 9303,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9271, 9272, 9301, 9302)],
        "layout": "Verified the order and duration of all 20 intervals, cumulative energy readings, last scores and decisions, per-batch and per-correct device energy and the four-way comparison.",
    }, check(m.focus.read(9271), m.focus.read(9272), m.read(9301), m.read(9302))


if __name__ == "__main__":
    m.io.save(m.file(9303, "verify"), *report())
