"""R5645. Is the information in the frozen recurrent state linearly accessible?"""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_late_prior as train
import rtm_carry_online_budget_confirmation_source_layout_audit as old
import rtm_carry_online_budget_confirmation_source_readout as readout

check, ref, prev = old.check, old.ref, old.prev
REG = "0dcd2414bcc75f76ecc01a4b3d67a1b0eb9f64de"
LOCK = "1a2452e4423c9597cb2ca7703d4b5c15dac38ce945bd7b8dfd6efd2afc2d305c"
DEST = check.ROOT / "rtm-autoresearch-5645-confirmation-source-retune.json"
RAW = DEST.with_suffix(".npz")
ARMS = (*old.score.ARMS, "counts", "teacher", "reference", "frozen", "ignore")
CONTROLS = ("off", "preMLP", "direct", "reset", "counts", "teacher", "reference")
REPLAY = ("clean", "corrupt", "retract", "restore")


def fit_seed(v, index, frequency, posterior):
    states = [*v[f"states_{index}"], readout.raw_features(v["grid"])]
    coeff = np.stack([readout.fit(x, frequency, posterior) for x in states])
    forecasts = np.stack(
        [readout.predict(x, b) for x, b in zip(states, coeff, strict=True)]
    )
    base = f"audit_{index}_"
    replay = np.stack(
        [readout.predict(v[base + event + "States"][-1], coeff[0]) for event in REPLAY]
    )
    expected = forecasts[0, v[base + "ids"]]
    np.testing.assert_allclose(
        replay[[0, 3]], np.stack([expected, expected]), atol=1e-8, rtol=0
    )
    return coeff, forecasts, replay


def gates(scores):
    if scores.shape != (3, 3, len(ARMS), 3) or not np.isfinite(scores).all():
        raise ValueError("Need all matched arms, seeds and laws")
    hidden = scores[:, :, 0:1, :2]
    bases = np.take(scores, [ARMS.index(k) for k in ("frozen", "ignore")], axis=2)
    ctrl = np.take(scores, [ARMS.index(k) for k in CONTROLS], axis=2)
    gains = bases[..., :2] - hidden
    advantages = ctrl[..., :2] - hidden
    transfer = (gains >= 0.0001).all((2, 3))
    unique = transfer & (advantages > 0).all((2, 3))
    return {
        "transfer": transfer,
        "unique": unique,
        "advantages": advantages,
        "gains": gains,
    }


def summarize(scores, replay):
    flags = gates(scores)
    recovery = np.abs(replay[:, 0] - replay[:, 3]).max()
    if not recovery <= 1e-8:
        raise ValueError("Failed to restore the retuned forecast")
    d = {
        "mean": scores.mean(0).tolist(),
        "recovery": float(recovery),
        "corruption": np.abs(replay[:, 0] - replay[:, 1]).max(1).tolist(),
        "winsVsControls": (flags["advantages"] > 0).all(-1).sum(0).tolist(),
    }
    for k in ("transfer", "unique"):
        d[k + "Count"] = flags[k].sum(0).tolist()
        d[k] = bool(flags[k][:, 2].all())
    return d, flags


def evaluate(truth, p, fitted, actual, cost):
    by = np.stack(
        [
            [prev.score.evaluate(law, x, fitted, actual, cost, 1.0) for x in p]
            for law in truth
        ]
    )
    return np.concatenate([by, by.mean(0, keepdims=True)])


def training(grid, rates):
    samples = [train.sample(train.prior(grid, q), i) for i, q in enumerate(rates)]
    counts, teacher = map(np.stack, zip(*samples, strict=True))
    return counts, teacher


def report():
    prev.verify(old.DEST, LOCK)
    prev.verify(ref.DEST, old.LOCK)
    src, data = check.load(0)
    if set(train.PATHS) & {p for paths in ref.twins.PATHS for p in paths}:
        raise ValueError("Training and evaluation paths overlap")
    grid = np.indices(train.SHAPE).reshape(3, -1).T
    rates = np.stack([check.policy.controls(data, i)[0] for i in range(3)])
    counts, teacher = training(grid, rates)
    cost = float(data["cost"])
    doc = {
        "run": 5645,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "controls": CONTROLS,
        "laws": old.score.LAWS,
        "fields": old.score.FIELDS,
        "penalty": readout.PENALTY,
        "trainPaths": train.PATHS,
        "trainPrior": train.PRIOR.tolist(),
        "checkCost": cost,
        "samples": train.N,
        "distinctRows": (counts > 0).sum(1).tolist(),
        "replay": REPLAY,
        "axes": {
            "grid": "row segment",
            "counts": "seed row",
            "teacher": "seed row",
            "theta": "seed firstSevenArms coefficient",
            "predictions": "seed arm row",
            "replay": "seed event id",
            "scores": "seed law arm field",
            "mean": "law arm field",
            "transfer": "seed law",
            "unique": "seed law",
            "advantages": "seed law control loss",
            "winsVsControls": "law control",
            "gains": "seed law (frozen,ignore) loss",
        },
    }
    raw = {"grid": grid, "counts": counts, "teacher": teacher, "rates": rates}
    with np.load(ref.RAW) as base, np.load(old.RAW) as locked:
        np.testing.assert_array_equal(base["q"][1:], rates)
        idx = ref.merged(base["rows"])
        truth = np.stack([ref.reduce(law, idx) for law in base["truth"]])
        reference = base["predictions"][1:, 2, :][
            :, np.unique(idx, return_index=True)[1]
        ]
        np.testing.assert_allclose(
            reference[:, idx], base["predictions"][1:, 2], rtol=0, atol=1e-12
        )
        for j, name in enumerate(check.MODELS):
            meta, weights = old.comparison.read(j)
            check.audit(meta, src["raw"], weights)
            record, v = old.read(j)
            old.audit(record, v, meta, weights)
            np.testing.assert_array_equal(v["grid"], grid)
            coeff, p, replay = map(
                np.stack,
                zip(
                    *(fit_seed(v, i, counts[i], teacher[i]) for i in range(3)),
                    strict=True,
                ),
            )
            frozen = old.forecasts(v)[:, 0, :, 0]
            preds = np.concatenate(
                [
                    p,
                    np.stack(
                        [teacher, reference, frozen, np.full_like(frozen, 0.5)], axis=1
                    ),
                ],
                axis=1,
            )
            panel = np.stack(
                [evaluate(truth, preds[i], rates[i], data["q"], cost) for i in range(3)]
            )
            for k, expected in (
                ("reference", locked[name + "_reference"]),
                ("frozen", locked[name + "_scores"][:, :, 1, 0]),
                ("ignore", locked[name + "_ignore"]),
            ):
                np.testing.assert_allclose(
                    panel[:, :, ARMS.index(k)], expected, atol=1e-12, rtol=0
                )
            doc[name], flags = summarize(panel, replay)
            arrays = {
                "theta": coeff,
                "predictions": preds,
                "replay": replay,
                "scores": panel,
                **flags,
            }
            raw.update({name + "_" + k: v for k, v in arrays.items()})
    for arm in ("direct", "off", "counts", "teacher", "reference", "ignore"):
        k = ARMS.index(arm)
        np.testing.assert_allclose(
            raw["qwen_scores"][:, :, k],
            raw["gemma_scores"][:, :, k],
            atol=1e-12,
            rtol=0,
        )
    for key in ("transfer", "unique"):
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
                    "fields",
                    "controls",
                    "replay",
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
