"""R8892. Question-specific blank-report thresholds and their additional cost."""

import numpy as np
import rtm_repair_memodayblankreport_data as data
import rtm_repair_memodaybulletin_data as bulletin
from rtm_repair_memodayonestate_score import _codes

SEED = 888702
TIMED = (0, 0, 2, 3, 1)


def _effects(correct):
    """Use the same bilingual family draws on all five accuracy differences."""
    counts = correct.sum(-1)
    fixed, blank = counts[:, 0], counts[:, 1]
    changes = np.concatenate(
        (
            (blank - fixed)[:, :, [0, 2]],
            blank[:, :, 2:3] - blank[:, :, [0, 1, 3]],
        ),
        axis=2,
    )
    families = changes.reshape(2, 32, 2, 5).sum(2)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    simulated = families[:, draws].sum(2) / 256
    ci = np.moveaxis(np.quantile(simulated, (0.025, 0.975), axis=1), 0, -1)
    gains = families.sum(1)
    return {
        "delta": gains / 256,
        "ci": ci,
        "passed": (gains[:, :2] >= 8)
        & (blank.sum(1)[:, [0, 2]] * 100 >= 55 * 256)
        & (ci[:, :2, 0] > 0),
        "unique": ((gains[:, 2:] >= 6) & (ci[:, 2:, 0] > 0)).all(1),
    }


def _cost(raw, old, choice, fixed, target, hits):
    """Charge one selected blank run, including its independent prefix, per policy."""
    p = np.arange(64)
    arms = np.stack(
        (np.zeros_like(choice), np.ones_like(choice), 2 + choice, 4 + choice)
    )

    def selected(key):
        x = np.stack([row[key] for row in raw])
        if (
            x.shape != (2, 6, 64)
            or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError(f"Invalid measurement {key}")
        return x[:, arms, p]

    wall = selected("wallMs").astype(np.float64, copy=False)
    prior = np.stack([row["wallMs"] for row in old])
    if (
        prior.shape != (2, 5, 64, 4)
        or not np.isfinite(prior).all()
        or (prior <= 0).any()
        or (wall <= 0).any()
    ):
        raise ValueError("Expected positive durations for reports and blank references")
    extra = wall.sum(2)
    old_wall = prior.sum((2, 3), dtype=np.float64)
    estimated = old_wall + extra[:, TIMED]
    timed = _codes(np.stack([row["timedPred"] for row in old]), prior.shape, 2)
    drift = (timed != fixed.transpose(0, 2, 1, 3)[:, TIMED]).sum((2, 3))
    old_hits = (timed == target).sum((2, 3))
    new_hits = hits[:, TIMED]
    # Energy is available for whole eight-policy blocks only. Retain all six arms.
    counters = np.stack([row["mJ"] for row in raw])
    if counters.shape != (2, 6, 8, 2) or counters.dtype.kind not in "iu":
        raise ValueError("Expected eight integer energy intervals per blank arm")
    start, end = np.moveaxis(counters, -1, 0)
    valid = ((start >= 0) & (end > start)).all(-1)
    joules = np.full((2, 6), -1.0)
    joules[valid] = (end[valid] - start[valid]).sum(-1) / 1000
    return {
        "wallMs": extra,
        "wallQuantile": np.quantile(wall, (0.5, 0.95), axis=2).transpose(1, 2, 0),
        "cpuMs": selected("cpuMs").sum(2, dtype=np.float64),
        "tokens": selected("tokens").sum(2),
        "forwards": selected("forwards").sum(2),
        "peak": selected("peakExtra").max(2),
        "cachePeak": selected("cacheBytes").max(2),
        "basePeak": selected("baseBytes").max(2),
        "energyJ": joules,
        "timedHits": old_hits,
        "drift": drift,
        "oldWallMs": old_wall,
        "estimatedWallMs": estimated,
        "oldGoodput": 1000 * old_hits / old_wall,
        "estimatedGoodput": 1000 * new_hits / estimated,
        "faster": new_hits * old_wall > old_hits * estimated,
    }


def summarize(raw, old, choice, baseline, pred, truth):
    choice = _codes(choice, (64,), 2)
    source = _codes(truth["source"], (64,), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    target = _codes(truth["target"], (64, 4), 2)
    p = np.arange(64)
    np.testing.assert_array_equal(target, reports[p, :, source])
    shape = (2, 64, 4, 2, 4)
    versions = np.stack([_codes(x, shape, 2) for x in (baseline, pred)], axis=1)
    selected = np.where(
        choice[None, None, :, None, None], versions[..., 1, :], versions[..., 0, :]
    )
    correct = selected == target[None, None, :, None]
    follows = selected == reports[p, :, choice][None, None, :, None]
    both = versions == reports.transpose(0, 2, 1)[None, None, :, None]
    hits = correct.sum((2, 4))
    return {
        "hits": hits,
        "fidelity": follows.sum((2, 4)),
        "yes": selected.sum((2, 4)),
        "changed": (versions[..., 0, :] != versions[..., 1, :]).sum((2, 4)),
        "joint": both.all(4).sum((2, 4)),
        **_effects(correct),
        **_cost(raw, old, choice, selected[:, 0], target, hits[:, 1]),
    }


def report():
    choice = bulletin.read(8874)["choice"]
    old = [bulletin.read(n) for n in (8875, 8876)]
    baseline = bulletin.read(8877)["pred"][:, :, :4]
    raw = [data.read(n) for n in (8889, 8890)]
    pred = data.read(8891)["pred"]
    return {
        "run": 8892,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8874, 8875, 8876, 8877, 8889, 8890, 8891)],
        "seed": SEED,
        "layout": (
            "Model, fixed/blank, direct/off/internal/explicit. Changes compare source "
            "instructions. Paired effects compare blank to fixed for direct and internal "
            "then blank internal to blank direct/off/explicit. Blank measurements use "
            "the chosen source, ms including prefix, per-policy p50/p95 and peak bytes. "
            "Joules are separate for all six blank arms, -1 if unavailable. Prior and "
            "estimated totals follow direct, memo direct, internal, explicit, off. "
            "Estimated correct/s adds blank computation to prior durations without "
            "charging lookup or threshold replacement. No new end-to-end measurement."
        ),
    }, summarize(raw, old, choice, baseline, pred, bulletin.labels())


if __name__ == "__main__":
    data.io.save(data.file(8892, "score"), *report())
