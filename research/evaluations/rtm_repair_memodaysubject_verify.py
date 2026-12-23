"""R8687. Reconstruct prompt pairs, independent native reads, dates and costs."""

import numpy as np
import rtm_repair_memodaysubject_data as data
from rtm_repair_memodaystatus_check import _decode, _source, inspect_trace
from rtm_repair_memodaystatus_cost import recount as cost
from rtm_repair_memodaysubject_grade import recount
from rtm_repair_memodaysubject_recount import confirm


def native(raw, ep, public, correction):
    # The ordinary receipt and original sign edits have their own independent checks.
    base = inspect_trace(raw, ep, correction)
    sel = np.arange(120) * 256 // 120
    alt = public["swap"][sel]
    ix = raw["sample"]
    z = _decode(ep)[ix] ^ correction[sel, ix // 4]
    flipped = (z % 2) * 2 + z // 2
    actual = raw["pairedNative"]
    answers = raw["pairedReceipt"]
    if actual.shape != (3, 3, 120, 8) or answers.shape != (3, 3, 120, 9):
        raise ValueError("Missing paired replay")
    other = raw["logits"][:, alt, flipped]
    first = raw["logits"][:, sel, z]
    joined = (_source(first) + _source(other)) / 2
    clean = (
        _source(raw["native"][:, :2].swapaxes(1, 2))
        + _source(actual[:, :2].swapaxes(1, 2))
    ) / 2
    flips = np.count_nonzero((clean >= 0) != (joined >= 0))
    expected = []
    seeds = np.arange(3)[:, None]
    for margin in (joined, -joined, joined):
        chosen = ep["dates"][ix // 4, (margin < 0).astype(int)]
        writer = raw["values"][seeds, sel, chosen]
        expected.append(np.concatenate((margin[..., None], writer), axis=-1))
    expected = np.stack(expected, axis=1)
    ref = np.concatenate((other.swapaxes(1, 2), expected[:, 0, None, :, 1:]), axis=1)
    score_err = np.max(abs(expected - answers))
    live_err = np.max(abs(ref - actual))
    flips += np.count_nonzero(ref.argmax(-1) != actual.argmax(-1))
    flips += np.count_nonzero((expected[..., 0] >= 0) != (answers[..., 0] >= 0))
    flips += np.count_nonzero(
        expected[..., 1:].argmax(-1) != answers[..., 1:].argmax(-1)
    )
    restore = np.max(abs(answers[:, 0] - answers[:, 2]))
    general = raw["pairedGeneral"]
    if general.shape != (3, 120, 4):
        raise ValueError("Missing general control")
    idle = np.max(np.abs(general[..., 0]))
    ok = bool(
        base["valid"]
        and max(live_err, score_err, restore) < 0.003
        and idle == 0
        and flips == 0
    )
    return {
        **{"base_" + k: v for k, v in base.items()},
        "nativeError": live_err,
        "receiptError": score_err,
        "nativeFlips": flips,
        "restoreError": restore,
        "disabledMax": idle,
        "forcedFlip": np.mean(general[..., 2] != general[..., 3]),
        "traceValid": ok,
    }


def evaluate(config, first, recount_fn):
    public, ep, lock, score = [config.read(first + n) for n in (0, 1, 4, 5)]
    order = config.permutation().argsort()
    pred = lock["prediction"]
    np.testing.assert_equal(ep["calls"], 224)
    np.testing.assert_array_equal(public["trainSwap"], np.arange(128) ^ 2)
    np.testing.assert_array_equal(
        ep["trainY"], np.array(config.GRID).T[np.arange(128) % 4 // 2]
    )
    grid = _decode(ep).reshape(32, 4)
    live = np.stack([grid // 2, grid % 2], axis=-1)
    history = ep["histFlags"][order]
    different = (grid % 2 != grid // 2) ^ (history[:, :, 0] != history[:, :, 1])[
        ..., None
    ]
    target = np.empty_like(score["target"])
    for i, row in enumerate(target):
        trial = live[..., i % 4 // 2] != i % 2
        row[:] = ep["dates"][np.arange(32)[:, None], trial.astype(int)]
    np.testing.assert_array_equal(score["target"], target)
    np.testing.assert_array_equal(score["conflict"], different)
    replay = recount_fn(pred[:, :, :, order], target, different)
    for k, v in replay.items():
        np.testing.assert_allclose(score[k], v, atol=1e-12, rtol=0)
    records = []
    for i in range(2):
        raw = config.read(first + 2 + i)
        correction = confirm(ep, public, lock, raw, i, config)
        stats = native(raw, ep, public, correction)
        paired = {k: raw["paired_" + k] for k in ("time", "timedPred", "order", "plan")}
        for k in ("order", "plan"):
            np.testing.assert_array_equal(paired[k], raw[k])
        measurements = cost(paired, pred[i, 0, :13], target[config.permutation()])
        for k, v in measurements.items():
            np.testing.assert_allclose(score["cost_" + k][i], v, atol=1e-10, rtol=1e-12)
        checks = [
            measurements["correctPerSecond"][0] > measurements["correctPerSecond"][k]
            and measurements["batchMs"][0, 1] <= measurements["batchMs"][k, 1]
            and measurements["incrementMiB"][0] <= measurements["incrementMiB"][k]
            for k in (1, 2)
        ]
        np.testing.assert_equal(
            bool(measurements["valid"] and all(checks)), score["efficient"][i].item()
        )
        records.append(stats)
    out = {k: np.asarray([v[k] for v in records]) for k in records[0]}
    restored = (pred[:, :, 0] == pred[:, :, 11]).all(axis=(1, 2, 3, 4))
    changed = np.count_nonzero(pred != pred[:, :, :1], axis=(3, 4, 5))
    np.testing.assert_array_equal(score["changes"], changed)
    better = (replay["rate"][:, 0, :1] - replay["rate"][:, 0, 1:] >= 0.02) & (
        replay["interval"][:, 0, :, 0] > 0
    )
    np.testing.assert_array_equal(score["better"], better)
    np.testing.assert_array_equal(score["improved"], better[:, 6])
    np.testing.assert_array_equal(
        score["roleGate"], (replay["byLanguage"][:, :, 1, 0] >= 0.60).all(1)
    )
    direct = better[:, [j - 1 for j in (1, 2, 3, 4, 5, 6, 8, 13, 14, 15, 16)]].all(1)
    np.testing.assert_array_equal(score["directGate"], direct)
    valid = out["traceValid"] & restored
    return {
        "run": first + 6,
        "registration": config.REG,
        "sources": [config.PINS[n] for n in range(first, first + 6)],
        "layout": "Replay 17 panels, all native sample logits, family intervals and four timed outputs. Separate measurement validity from scientific criteria.",
    }, {
        **out,
        "restored": restored,
        "compiledEqual": (changed[:, :, 12] == 0).all(1),
        "valid": valid,
        "unique": direct & valid,
        "improved": score["improved"] & valid,
        "roleGate": score["roleGate"] & valid,
        "efficient": score["efficient"] & valid,
        "costValid": score["cost_valid"],
    }


def report():
    return evaluate(data, 8681, recount)


if __name__ == "__main__":
    data.io.save(data.file(8687, "verify"), *report())
