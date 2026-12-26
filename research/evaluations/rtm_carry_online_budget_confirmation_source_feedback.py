"""R5637. Estimate forecast strength from noisy verifications, then score new cases."""

import json
import math

import numpy as np
import rtm_carry_online_budget_confirmation_source_attenuation as old
import rtm_carry_online_budget_confirmation_source_probe_fit as fit
import rtm_carry_online_budget_confirmation_source_probe_score as score

check, shift = old.check, old.shift
REG = "9d7e59b130b8bd9c172bece1619789f88df8e5fa"
LOCK = "9640c346bf1d75781fbcbc529460ed73fd92a9c2e5a468be20ffe9379b512518"
DEST = check.ROOT / "rtm-autoresearch-5637-confirmation-source-feedback.json"
RAW = DEST.with_suffix(".npz")
GATES = ("improved", "strict", "unique")
QUANTILES = (0.05, 0.5, 0.95)


def qualify(aligned, baseline):
    if aligned.shape != (2, 3, 64, 8, 3) or baseline.shape != (2, 8, 3):
        raise ValueError("Need both laws, sizes, repeats, arms and all metrics")
    hidden = aligned[..., 0, :2]
    full = baseline[:, None, None, 0, :2]
    improve = (hidden[1] < full[1]).all(-1) & (hidden[0] < full[0] + 0.001).all(-1)
    strict = (hidden < full).all((0, 3))
    ctrls = np.take(aligned, [shift.ARMS.index(k) for k in old.CONTROLS], axis=3)
    wins = (hidden[..., None, :] < ctrls[..., :2]).all((0, 3, 4))
    return np.stack([improve, strict, improve & wins], axis=-1)


def payback(price, improvement):
    return math.ceil(price / improvement) if improvement > 0 else None


def verify(path, lock):
    if (
        check.sha(path) != lock
        or check.sha(path.with_suffix(".npz")) != json.loads(path.read_text())["raw"]
    ):
        raise ValueError("Unrecognized prior results")


def forecasts(data, v, i):
    fitted, direct = check.policy.controls(data, i)
    return fitted, np.stack(
        [
            *v[f"predictions_{i}"][:, :, 0],
            direct[:, 0],
            shift.unseen.robust(data["grid"], fitted),
        ]
    )


def evaluate(joints, probs, fitted, data, lambdas):
    if lambdas.shape[-1] != len(probs):
        raise ValueError("One strength per arm required")
    return np.stack(
        [
            np.stack(
                [
                    score.evaluate(
                        joint,
                        p,
                        fitted,
                        data["q"],
                        float(data["cost"]),
                        lambdas[..., k],
                    )
                    for k, p in enumerate(probs)
                ],
                axis=-2,
            )
            for joint in joints
        ]
    )


def summarize(x):
    # Average and quantiles over independently sampled histories within a seed.
    return {
        "mean": x.mean(3).tolist(),
        "quantiles": np.quantile(x, QUANTILES, axis=3).tolist(),
    }


def describe(panel, estimates, full, price):
    aligned = np.stack([panel[:, 0, 0], panel[:, 1, 1]], axis=1)
    stale = np.stack([panel[:, 0, 1], panel[:, 1, 0]], axis=1)
    flags = np.stack([qualify(a, b) for a, b in zip(aligned, full, strict=True)])
    savings = full[:, 1, None, 0, 1] - aligned[:, 1, :, :, 0, 1].mean(2)
    counts = flags.sum(2)
    doc = {
        "counts": counts.tolist(),
        "improved": bool((counts[:, -1, 0] >= 60).all()),
        "pass": bool((counts[:, -1, 2] >= 60).all()),
        "paybackBySeed": [
            [payback(x, y) for x, y in zip(price, row, strict=True)] for row in savings
        ],
        "paybackPooled": [
            payback(x, y) for x, y in zip(price, savings.mean(0), strict=True)
        ],
        "full": full.tolist(),
        "aligned": summarize(aligned),
        "stale": summarize(stale),
        "lambda": summarize(estimates[..., 2]),
    }
    return doc, flags


def report():
    verify(old.DEST, LOCK)
    verify(shift.DEST, old.LOCK)
    src, data = check.load(0)
    cost = float(data["cost"])
    if cost != 0.0015 or old.strength.FIELDS[:3] != score.FIELDS:
        raise ValueError("Price or fields changed")
    price = [cost * m for m in fit.SIZES]
    doc = {
        "run": 5637,
        "registration": REG,
        "source": LOCK,
        "arms": shift.ARMS,
        "controls": old.CONTROLS,
        "laws": old.LAWS,
        "sizes": fit.SIZES,
        "repeats": fit.REPEATS,
        "checkCost": cost,
        "historyCost": price,
        "quantiles": QUANTILES,
        "gates": GATES,
        "fields": score.FIELDS,
        "fit": fit.FIELDS,
        "axes": {
            "draws": "historyLaw size repeat gridRow verificationBit",
            "estimates": "seed historyLaw size repeat arm fit",
            "panel": "seed testLaw historyLaw size repeat arm field",
            "flags": "seed size repeat gate",
            "counts": "seed size gate",
            "full": "seed testLaw arm field",
            "mean": "seed testLaw size arm [field]. Lambda indexed by historyLaw.",
            "quantiles": "quantile followed by mean axes. Across repeats within each seed.",
            "payback": "Additional queries in the unseen law at the average savings vs full strength. Null for nonpositive savings.",
        },
    }
    raw = {}
    with np.load(shift.RAW) as x, np.load(old.RAW) as ref:
        np.testing.assert_array_equal(x["grid"], data["grid"])
        np.testing.assert_array_equal(ref["arms"], shift.ARMS)
        joints = (data["joint"], x["joint"])
        draws = np.stack(
            [
                [
                    [fit.sample(joint, data["q"], e, m, r) for r in range(fit.REPEATS)]
                    for m in fit.SIZES
                ]
                for e, joint in enumerate(joints)
            ]
        )
        np.testing.assert_array_equal(
            draws.sum((-1, -2)),
            np.broadcast_to(np.array(fit.SIZES)[None, :, None], draws.shape[:3]),
        )
        raw["draws"] = draws
        for j, name in enumerate(check.MODELS):
            meta, v = shift.comparison.read(j)
            check.audit(meta, src["raw"], v)
            estimates, panels, full = [], [], []
            for i in range(3):
                fitted, probs = forecasts(data, v, i)
                est = fit.estimate(draws, probs, fitted)
                estimates.append(est)
                panels.append(evaluate(joints, probs, fitted, data, est[..., 2]))
                grid = np.broadcast_to(np.array(old.strength.LAMBDAS)[:, None], (3, 8))
                fixed = evaluate(joints, probs, fitted, data, grid)
                expected = np.stack(
                    [
                        ref[f"{name}_distilled_{law}_scores"][i, :, :, 0, :3].swapaxes(
                            0, 1
                        )
                        for law in old.LAWS
                    ]
                )
                np.testing.assert_allclose(fixed, expected, rtol=0, atol=1e-12)
                full.append(fixed[:, 0])
            panel, estimates, full = map(np.stack, (panels, estimates, full))
            doc[name], flags = describe(panel, estimates, full, price)
            raw.update(
                {
                    name + "_panel": panel,
                    name + "_estimates": estimates,
                    name + "_flags": flags,
                    name + "_full": full,
                }
            )
    for k in (2, 3, 6, 7):
        np.testing.assert_allclose(
            raw["qwen_panel"][..., k, :],
            raw["gemma_panel"][..., k, :],
            rtol=0,
            atol=1e-12,
        )
    for key in ("improved", "pass"):
        doc[key] = all(doc[n][key] for n in check.MODELS)
    return doc, raw


def save(doc, raw):
    old.check_arrays(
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
