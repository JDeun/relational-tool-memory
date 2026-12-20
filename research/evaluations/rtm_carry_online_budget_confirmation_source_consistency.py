"""R5639. Estimate a common strength from unlabeled recent mismatch counts."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_coherence as coherence
import rtm_carry_online_budget_confirmation_source_selection as trial

prev = trial.prev
check, shift = prev.check, prev.shift
REG = "348fc0da655913d7c224141c6ddb6dd5b6a81932"
LOCK = "2b631c2e4226ceab0f764966162fe981e5a396906710732af9434c26cab4d92f"
DEST = check.ROOT / "rtm-autoresearch-5639-confirmation-source-consistency.json"
RAW = DEST.with_suffix(".npz")


def paired(panel, reference):
    if panel.shape != (3, 2, 2, 3, 64, 8, 3) or reference.shape != panel.shape:
        raise ValueError("Expected paired panels for both laws and all arms")
    delta = panel[:, 1, 1, :, :, 0, :2] - reference[:, 1, 1, :, :, 0, :2]
    means = delta.mean(2)
    wins = (delta < 0).all(-1).sum(2)
    return {
        "meanDelta": means.tolist(),
        "pairedWins": wins.tolist(),
        "beatsTilt": bool((means[:, -1] < 0).all()),
    }


def calibrate(data, counts):
    if counts.shape != (2, 3, 64, 4913):
        raise ValueError("Need all R5638 histories")
    sizes = np.array(trial.strata.SIZES) * 4
    np.testing.assert_array_equal(
        counts.sum(-1), np.broadcast_to(sizes[None, :, None], counts.shape[:-1])
    )
    return np.stack(
        [
            coherence.estimate(
                counts, data["grid"][:, 2], check.policy.controls(data, i)[0]
            )
            for i in range(3)
        ]
    )


def report():
    prev.verify(trial.DEST, LOCK)
    prev.verify(prev.DEST, trial.LOCK)
    prev.verify(shift.DEST, prev.old.LOCK)
    src, data = check.load(0)
    with np.load(shift.RAW) as f:
        np.testing.assert_array_equal(f["grid"], data["grid"])
        joints = (data["joint"], f["joint"])
    with np.load(trial.RAW) as f:
        # No selected bits, forecasts, or previous scores enter calibration.
        counts = f["counts"].sum(-2)
    est = calibrate(data, counts)
    all_arms = np.broadcast_to(est[..., None, :], (*est.shape[:-1], 8, 3))
    doc = {
        "run": 5639,
        "registration": REG,
        "source": LOCK,
        "laws": prev.old.LAWS,
        "arms": shift.ARMS,
        "controls": prev.old.CONTROLS,
        "sizes": [4 * k for k in trial.strata.SIZES],
        "historyCost": [0, 0, 0],
        "repeats": 64,
        "checkCost": float(data["cost"]),
        "fields": prev.score.FIELDS,
        "fit": coherence.FIELDS,
        "gates": prev.GATES,
        "quantiles": prev.QUANTILES,
        "axes": {
            **json.loads(prev.DEST.read_text())["axes"],
            "estimates": "seed historyLaw size repeat fit. Shared by all arms and backbones.",
            "meanDelta": "seed size loss, aligned unseen, internal arm minus R5638 highIPW.",
            "pairedWins": "seed size, both metrics better than highIPW in the same repeat.",
            "historyCounts": "historyLaw size repeat gridRow",
        },
    }
    del doc["axes"]["draws"], doc["axes"]["payback"]
    raw = {"estimates": est, "historyCounts": counts}
    with np.load(trial.RAW) as ref:
        np.testing.assert_array_equal(ref["designs"], trial.ipw.DESIGNS)
        for j, name in enumerate(check.MODELS):
            meta, v = shift.comparison.read(j)
            check.audit(meta, src["raw"], v)
            panels = []
            for i in range(3):
                fitted, p = prev.forecasts(data, v, i)
                panels.append(
                    prev.evaluate(joints, p, fitted, data, all_arms[i, ..., 2])
                )
            panel = np.stack(panels)
            full = ref[name + "_full"]
            info, flags = prev.describe(panel, all_arms, full, [0, 0, 0])
            del info["paybackBySeed"], info["paybackPooled"]
            info.update(paired(panel, ref[name + "_panel"][..., 0, :, :]))
            doc[name] = info
            raw.update(
                {name + "_panel": panel, name + "_flags": flags, name + "_full": full}
            )
    for k in (2, 3, 6, 7):
        np.testing.assert_allclose(
            raw["qwen_panel"][..., k, :],
            raw["gemma_panel"][..., k, :],
            rtol=0,
            atol=1e-12,
        )
    for key in ("improved", "pass", "beatsTilt"):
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
