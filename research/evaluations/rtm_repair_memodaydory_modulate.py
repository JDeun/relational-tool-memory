"""Pre-score pilot stage. No target generator or report-type mapping."""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_paircheck import EXPECTED, _validate

REG = "010b434ff3a2651c9d6ed51d8ce93e9d345b16d9"
ARMS = tuple(EXPECTED["arms"])
RULES = ("past", "mean", "hard", "soft", "doubleHard", "doubleSoft", "mixture")


def capture(folder):
    import rtm_repair_memodaycopyplan_data as plan
    import rtm_repair_memodayscalelog_data as route
    from rtm_prefix_locks import PINS
    from rtm_repair_memodaycopyplan_measure import inputs, measure, policies

    bank = inputs(route.read(9329)["route"], 976101)
    obs = measure(bank, *policies(plan.read(9668)), seed=976103)
    io.save(
        folder / "measure.json",
        {
            "registration": REG,
            "sources": [PINS[9329], PINS[9668]],
            "sqlite": sqlite3.sqlite_version,
            "seeds": [976101, 976102, 976103],
            "layout": "Independent R9750-format histories. Use evidence from policy zero only.",
        },
        {**bank, **obs},
    )


def rules(u, v, p):
    """Seven sign tests. Average the two orientations only after scoring."""
    midpoint = (u + v) / 2.0
    gap = (u - v) / 2.0
    hard = np.where(p > 0.5, -gap, gap)
    soft = (1.0 - 2.0 * p) * gap
    yield u > 0
    yield midpoint > 0
    yield np.where(p > 0.5, v, u) > 0
    yield midpoint + soft > 0
    yield midpoint + 2.0 * hard > 0
    yield midpoint + 2.0 * soft > 0
    a, b = np.tanh(u / 2), np.tanh(v / 2)
    yield ((1.0 - p) * a + p * b) > 0


def project(scores, old, prob):
    """Compute all rules with the same evidence and no knowledge of the correct endpoint."""
    n = len(old)
    if not n or old.shape != (n, 32) or not np.isin(old, [-1, 1]).all():
        raise ValueError("Invalid history")
    if (
        scores.shape != (7, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Unexpected Dory output")
    if (
        prob.shape != (n, 3, 2, 4, 32)
        or prob.dtype != np.float64
        or not ((prob >= 0) & (prob <= 1)).all()
    ):
        raise ValueError("Invalid posterior")
    np.testing.assert_array_equal(prob[..., :2, :], prob[..., 2:, :])
    index = np.random.default_rng(976104).permutation(32)
    pairs = scores.reshape(7, 32, 2)[:, index].astype(np.float64)
    choose = (old[:, None, :] < 0) ^ np.arange(2, dtype=bool)[:, None]
    p = prob[..., None, :]
    pred = np.empty((7, 7, n, 3, 2, 4, 2, 32), bool)
    for arm, record in enumerate(pairs):
        # Site assignment is to the physical rows of the capture. No labels here.
        a, b = record.T
        u = np.where(choose, b, a)[:, None, None, None, :, :]
        v = np.where(choose, a, b)[:, None, None, None, :, :]
        for j, decision in enumerate(rules(u, v, p)):
            pred[j, arm] = decision
    np.testing.assert_array_equal(pred[..., :2, :, :], pred[..., 2:, :, :])
    return {"index": index, "pred": pred}


def freeze(folder, bank_sha, source, model_sha):
    path = source / "pair.json"
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in EXPECTED.items()):
        raise ValueError("Different model capture")
    if json.loads((folder / "measure.json").read_text())["registration"] != REG:
        raise ValueError("Different SQL run")
    raw = io.load(path, model_sha)
    _validate(raw)
    bank = io.load(folder / "measure.json", bank_sha)
    arrays = project(raw["scores"], bank["old"], bank["prob"][..., 0, :])
    io.save(
        folder / "seal.json",
        {
            "registration": REG,
            "sources": [bank_sha, model_sha],
            "arms": ARMS,
            "rules": RULES,
            "seed": 976104,
            "layout": "rule, arm, history, copy, twin, phase, orientation, site. index locates the physical pair for each site. No outcome join.",
        },
        arrays,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    sub.add_parser("capture").add_argument("folder", type=Path)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("folder", type=Path)
    frozen.add_argument("bank_sha")
    frozen.add_argument("source", type=Path)
    frozen.add_argument("model_sha")
    opts = cli.parse_args()
    if opts.stage == "capture":
        capture(opts.folder)
    else:
        freeze(opts.folder, opts.bank_sha, opts.source, opts.model_sha)
