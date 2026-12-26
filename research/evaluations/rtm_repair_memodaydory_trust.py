"""Freeze source choices and trigger policies using only observed probes."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "7a221e54e23d01275da11f682f7ffe218969db2f"
ARMS = ("base", "directX", "directZ", "rtm")
POLICIES = ("one", "two", "margin", "weighted", "shared", "past", "reverse")


def capture(dest):
    import sqlite3

    import rtm_repair_memodaycopyplan_data as basis
    import rtm_repair_memodayscalelog_data as source
    from rtm_repair_memodaycopyplan_measure import inputs, measure, policies

    bank = inputs(source.read(9329)["route"], 975901)
    observed = measure(bank, *policies(basis.read(9668)), seed=975903)
    io.save(
        dest / "measure.json",
        {
            "registration": REG,
            "sqlite": sqlite3.sqlite_version,
            "sources": [PINS[9329], PINS[9668]],
            "seeds": [975901, 975902, 975903],
            "layout": "R9750 capture format, independent histories and choice ordering.",
        },
        {**bank, **observed},
    )


def layout():
    rng = np.random.default_rng(975904)
    order = rng.permutation(32).reshape(4, 8)
    language = np.stack([rng.permutation([0, 0, 1, 1]) for _ in range(8)], axis=1)
    return order, language


def choose(margins, p):
    if not np.isfinite(margins).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid margins or probabilities")
    plain = np.argmin(abs(margins), axis=-1)
    merit = abs(1 - 2 * p) * np.exp(-np.logaddexp(0, abs(margins)))
    weighted = np.argmax(merit, axis=-1)
    return np.stack([plain, weighted, np.broadcast_to(plain[:1], plain.shape)]).astype(
        np.uint8
    )


def seal(scores, index, old, prob):
    if (
        scores.shape != (2, 4, 4, 8)
        or not np.isfinite(scores).all()
        or index.shape != (4, 8)
        or not np.array_equal(np.sort(index.ravel()), np.arange(32))
    ):
        raise ValueError("Expected frozen endpoints")
    if (
        old.shape != (len(old), 32)
        or prob.shape != (len(old), 3, 2, 4, 32)
        or not np.isin(old, (-1, 1)).all()
    ):
        raise ValueError("Malformed histories")
    order, language = layout()
    posterior = prob[..., order]
    past = old[:, None, None, None, order] < 0
    side = (past ^ (posterior > 0.5)).astype(np.uint8)
    flat = scores.reshape(2, 4, 32)[..., np.argsort(index.ravel())]
    offset = 4 * np.arange(8) + 2 * language

    def read(loop, source):
        return flat[loop][:, offset + source]

    one = read(0, side)
    pick = choose(one, posterior)
    first = one > 0
    second = read(1, side) > 0
    answers = np.empty((7, *one.shape), bool)
    answers[0] = first
    answers[1] = second
    for j, selected in enumerate(pick):
        answers[2 + j] = np.where(np.arange(8) == selected[..., None], second, first)
    answers[5] = read(0, past) > 0
    answers[6] = read(0, 1 - side) > 0
    for a, axis in ((answers, 5), (side, 3), (pick, 5)):
        np.testing.assert_array_equal(a.take([0, 1], axis), a.take([2, 3], axis))
    return {
        "order": order,
        "language": language,
        "side": side,
        "pick": pick,
        "pred": answers,
    }


def freeze(dest, digest, source, model_sha):
    bank = io.load(dest / "measure.json", digest)
    raw = io.load(source / "adaptive.json", model_sha)
    arrays = seal(raw["scores"], raw["layout"], bank["old"], bank["prob"][..., 0, :])
    io.save(
        dest / "seal.json",
        {
            "registration": REG,
            "sources": [digest, model_sha],
            "arms": ARMS,
            "policies": POLICIES,
            "seed": 975904,
            "layout": "pred axes policy, arm, history, copy, twin, phase, batch, context. pick axes margin/weighted/shared, arm, history, copy, twin, phase, batch. Order and language indexed by batch and context.",
        },
        arrays,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        capture(Path(sys.argv[1]))
    else:
        freeze(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4])
