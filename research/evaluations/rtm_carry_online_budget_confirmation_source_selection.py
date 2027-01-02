"""R5638. Compare three ways of allocating a fixed historical verification budget."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_feedback as prev
import rtm_carry_online_budget_confirmation_source_ipw as ipw
import rtm_carry_online_budget_confirmation_source_strata as strata

check, shift = prev.check, prev.shift
REG = "0e8db19eb72a02ffc8f44e49689986e48c588591"
LOCK = "1b598c14315e33c24b1730d016c4c5be94e82ed8b269e6f50c83411eeec884e6"
DEST = check.ROOT / "rtm-autoresearch-5638-confirmation-source-selection.json"
RAW = DEST.with_suffix(".npz")
PAIRS = ((0, 1), (0, 4), (2, 3), (2, 4))


def collect(joints, data):
    # Store only the visible histories and each design's selected bits.
    counts = np.empty((2, 3, 64, 2, strata.ROWS), dtype=np.int32)
    obs = np.empty((2, 3, 64, 3, 2, strata.ROWS, 2), dtype=np.int32)
    for e, law in enumerate(joints):
        for s, k in enumerate(strata.SIZES):
            for r in range(64):
                counts[e, s, r], obs[e, s, r] = strata.sample(
                    law, data["q"], data["grid"], e, k, r
                )
    return counts, obs


def advantage(losses):
    if losses.shape != (3, 3, 64, 5, 2) or not np.isfinite(losses).all():
        raise ValueError("Expected training seed, size, repeat, design, losses")
    delta = np.stack(
        [losses[:, :, :, i] - losses[:, :, :, j] for i, j in PAIRS], axis=3
    )
    paired = (delta < 0).all(-1)
    means = delta.mean(2)
    return {
        "meanDelta": means.tolist(),
        "wins": paired.sum(2).tolist(),
        "bothWins": paired.reshape(3, 3, 64, 2, 2).all(-1).sum(2).tolist(),
        "allocation": bool((means[:, -1, :2] < 0).all()),
        "reverseAllocation": bool((means[:, -1, 2:] < 0).all()),
    }


def analyze(data, joints, counts, obs, v, full):
    estimates, panels = [], []
    for i in range(3):
        fitted, p = prev.forecasts(data, v, i)
        by_env = []
        for c, b in zip(counts, obs, strict=True):
            # Batch by size to bound the working set.
            est = np.stack(
                [ipw.estimate(cc, bb, p, fitted) for cc, bb in zip(c, b, strict=True)]
            )
            by_env.append(est)
        est = np.stack(by_env)
        estimates.append(est)
        panels.append(prev.evaluate(joints, p, fitted, data, est[..., 2]))
        fixed = prev.evaluate(joints, p, fitted, data, np.ones(8))
        np.testing.assert_allclose(fixed, full[i], atol=1e-12, rtol=0)
    panel, est = map(np.stack, (panels, estimates))
    info = advantage(panel[:, 1, 1, :, :, :, 0, :2])
    flags = []
    for h, name in enumerate(ipw.DESIGNS):
        info[name], gate = prev.describe(
            panel[..., h, :, :],
            est[..., h, :, :],
            full,
            [float(data["cost"]) * k for k in strata.SIZES],
        )
        flags.append(gate)
        info[name]["endpoints"] = [
            (est[..., h, :, 2] == t).sum(3).tolist() for t in (0, 1)
        ]
    for k in ("improved", "pass"):
        info[k] = info["highIPW"][k]
    return info, {
        "estimates": est,
        "panel": panel,
        "flags": np.stack(flags, axis=-2),
        "full": full,
    }


def report():
    prev.verify(prev.DEST, LOCK)
    prev.verify(prev.old.DEST, prev.LOCK)
    prev.verify(shift.DEST, prev.old.LOCK)
    src, data = check.load(0)
    with np.load(shift.RAW) as f:
        np.testing.assert_array_equal(f["grid"], data["grid"])
        joints = (data["joint"], f["joint"])
    if (
        strata.SIZES != prev.fit.SIZES
        or ipw.FIELDS != prev.fit.FIELDS
        or float(data["cost"]) != 0.0015
    ):
        raise ValueError("Changed historical protocol")
    counts, obs = collect(joints, data)
    raw = {"counts": counts, "selected": obs}
    doc = {
        "run": 5638,
        "registration": REG,
        "source": LOCK,
        "laws": prev.old.LAWS,
        "arms": shift.ARMS,
        "controls": prev.old.CONTROLS,
        "sizes": strata.SIZES,
        "historySize": [4 * k for k in strata.SIZES],
        "historyCost": [0.0015 * k for k in strata.SIZES],
        "repeats": 64,
        "checkCost": 0.0015,
        "strata": strata.STRATA,
        "sampling": strata.DESIGNS,
        "designs": ipw.DESIGNS,
        "pairs": PAIRS,
        "fields": prev.score.FIELDS,
        "fit": ipw.FIELDS,
        "gates": prev.GATES,
        "quantiles": prev.QUANTILES,
        "axes": {
            **json.loads(prev.DEST.read_text())["axes"],
            "counts": "JSON within design: seed size gate. NPZ: historyLaw size repeat stratum gridRow",
            "selected": "historyLaw size repeat sampling stratum gridRow bit",
            "estimates": "seed historyLaw size repeat design arm fit",
            "panel": "seed testLaw historyLaw size repeat design arm field",
            "flags": "seed size repeat design gate",
            "endpoints": "zeroOrOne seed historyLaw size arm. Counts in 64 draws.",
            "meanDelta": "seed size pair loss, aligned unseen law, internal arm. First minus second.",
            "wins": "seed size pair. Both losses smaller on paired repeat.",
            "bothWins": "seed size tilt. Both losses smaller against naive and uniform on same repeat.",
        },
    }
    del doc["axes"]["draws"]
    with np.load(prev.RAW) as ref:
        for j, name in enumerate(check.MODELS):
            meta, v = shift.comparison.read(j)
            check.audit(meta, src["raw"], v)
            doc[name], arrays = analyze(
                data, joints, counts, obs, v, ref[name + "_full"]
            )
            raw.update({name + "_" + k: v for k, v in arrays.items()})
    for k in (2, 3, 6, 7):
        np.testing.assert_allclose(
            raw["qwen_panel"][..., k, :],
            raw["gemma_panel"][..., k, :],
            rtol=0,
            atol=1e-12,
        )
    for key in ("improved", "pass", "allocation", "reverseAllocation"):
        doc[key] = all(doc[n][key] for n in check.MODELS)
    return doc, raw


def save(doc, raw):
    prev.old.check_arrays(
        RAW,
        {
            **{
                k: doc[k]
                for k in (
                    "run",
                    "registration",
                    "arms",
                    "laws",
                    "sizes",
                    "fields",
                    "gates",
                    "fit",
                    "designs",
                    "sampling",
                    "pairs",
                    "strata",
                )
            },
            **raw,
        },
    )
    doc["raw"] = check.sha(RAW)
    buf = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(buf)
    if DEST.read_text() != buf:
        raise ValueError("Different replay")
    print(check.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())
