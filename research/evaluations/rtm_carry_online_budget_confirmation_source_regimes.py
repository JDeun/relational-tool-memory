"""R5647. Hold all predictions fixed under new times and response probabilities."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_all_times as broad
import rtm_carry_online_budget_confirmation_source_protected as old

prev, ref, check = old.prev, old.ref, old.check
REG = "a1387cb73c64f2f91bbda19da316011ac4d89c59"
LOCK = "5204058cb08278fe9bd34ed6c57a9f9af81e2188bb269a85ed9d06336c798d31"
DEST = check.ROOT / "rtm-autoresearch-5647-confirmation-source-regimes.json"
RAW = DEST.with_suffix(".npz")
PATHS = (
    ((34,), (38,), (46,)),
    ((34, 38), (38, 46), (42, 46)),
    ((7,), (19,), (29,)),
    ((7, 34), (19, 38), (29, 46)),
)
FAMILIES = ("lateSingle", "lateDouble", "earlySingle", "earlyAndLate")
RATES = ("original", "minus", "plus", "narrow")
METHODS = ("equal", "protected")
ARMS = (*old.ARMS, "broad")
CONTROLS = ("off", "preMLP", "direct", "reset", "counts", "teacher", "broad")
GATES = ("improves", "safe", "transfer", "unique")


def rates(q):
    return np.stack([q, q - 0.03, q + 0.03, q.mean() + 0.5 * (q - q.mean())])


def make_laws(actual):
    paths = {p for family in PATHS for p in family}
    seen = set(old.old.train.PATHS) | {p for family in ref.twins.PATHS for p in family}
    if len(paths) != 12 or paths & seen:
        raise ValueError("Overlapping configuration")
    grid = ref.split.grid()
    idx = ref.merged(grid)
    return np.stack(
        [
            [
                ref.reduce(ref.split.distribution(grid, q, p, np.full(3, 1 / 3)), idx)
                for q in actual
            ]
            for p in PATHS
        ]
    )


def score_seed(laws, p, fitted, actual, cost):
    # The forecast, fitted response probabilities and price cannot depend on the test cell.
    if p.shape != (2, len(ARMS), 2673):
        raise ValueError("Need fixed forecasts under both methods")
    result = np.empty((2, 4, 4, len(ARMS), 3))
    for method in range(2):
        for k, forecast in enumerate(p[method]):
            for a in range(4):
                for b in range(4):
                    result[method, a, b, k] = prev.score.evaluate(
                        laws[a, b], forecast, fitted, actual[b], cost, 1.0
                    )
    return result


def summarize(panel):
    if panel.shape != (3, 2, 4, 4, len(ARMS), 3) or not np.isfinite(panel).all():
        raise ValueError("Incomplete panel")
    i = ARMS.index("ignore")
    np.testing.assert_allclose(
        panel[:, 0, :, :, i], panel[:, 1, :, :, i], atol=1e-12, rtol=0
    )
    mean = panel.mean((2, 3))
    candidate = mean[:, 1, 0, :2]
    saved = mean[:, 1, i, :2] - candidate
    prior = mean[:, 0, 0, :2] - candidate
    harms = panel[:, 1, :, :, :, :2] - panel[:, 1, :, :, i : i + 1, :2]
    worst = harms.max((1, 2))
    improve = (saved >= 0.0001).all(-1) & (prior >= 0.0001).all(-1)
    safe = (worst[:, 0] <= 0.001).all(-1)
    ctrl = np.take(mean[:, 1, :, :2], [ARMS.index(k) for k in CONTROLS], axis=1)
    beat = (ctrl > candidate[:, None]).all(-1)
    flags = np.stack(
        [improve, safe, improve & safe, improve & safe & beat.all(-1)], axis=-1
    )
    doc = {
        "counts": flags.sum(0).tolist(),
        "mean": mean.mean(0).tolist(),
        "byFamily": panel.mean((0, 3)).tolist(),
        "byRate": panel.mean((0, 2)).tolist(),
        "earlyLate": np.stack(
            [panel[:, :, :2].mean((0, 2, 3)), panel[:, :, 2:].mean((0, 2, 3))]
        ).tolist(),
        "lostCells": (harms > 0.001).any(-1).sum((1, 2)).tolist(),
        "worst": worst.tolist(),
        "winCounts": beat.sum(0).tolist(),
        "saved": saved.tolist(),
        "vsEqual": prior.tolist(),
        "transfer": bool(flags[:, 2].all()),
        "unique": bool(flags[:, 3].all()),
    }
    return doc, {
        "scores": panel,
        "flags": flags,
        "mean": mean,
        "harms": harms,
        "beat": beat,
    }


def report():
    prev.verify(old.DEST, LOCK)
    prev.verify(old.old.DEST, old.LOCK)
    _, data = check.load(0)
    actual = rates(data["q"])
    cost = float(data["cost"])
    laws = make_laws(actual)
    doc = {
        "run": 5647,
        "registration": REG,
        "source": LOCK,
        "families": FAMILIES,
        "paths": PATHS,
        "rates": RATES,
        "actual": actual.tolist(),
        "methods": METHODS,
        "fields": prev.score.FIELDS,
        "arms": ARMS,
        "controls": CONTROLS,
        "gates": GATES,
        "cost": cost,
        "axes": {
            "laws": "family rate row path class",
            "predictions": "seed method arm row",
            "scores": "seed method family rate arm field",
            "mean": "method arm field in JSON, prepend seed in NPZ",
            "byFamily": "method family arm field",
            "byRate": "method rate arm field",
            "earlyLate": "(late,early) method arm field",
            "lostCells": "seed arm number of cells with excess loss above 0.001 on either metric",
            "worst": "seed arm loss. Largest protected harm over the 16 conditions vs ignore",
            "harms": "seed family rate arm loss, protected minus ignore",
            "beat": "seed control",
            "flags": "seed gate",
            "counts": "gate",
        },
    }
    raw = {"laws": laws, "actual": actual}
    with np.load(old.old.RAW) as a, np.load(old.RAW) as b:
        for k in ("grid", "rates", "counts", "arms"):
            np.testing.assert_array_equal(a[k], b[k])
        grid, fitted = a["grid"], a["rates"]
        np.testing.assert_array_equal(a["arms"], old.ARMS)
        broadp = np.stack([broad.posterior(grid, q) for q in fitted])
        raw.update(grid=grid, fitted=fitted)
        for name in check.MODELS:
            key = name + "_predictions"
            preds = np.stack(
                [np.concatenate([f[key], broadp[:, None]], axis=1) for f in (a, b)],
                axis=1,
            )
            raw[key] = preds
            panel = np.stack(
                [
                    score_seed(laws, p, q, actual, cost)
                    for p, q in zip(preds, fitted, strict=True)
                ]
            )
            d, v = summarize(panel)
            doc[name] = d
            raw.update({name + "_" + k: values for k, values in v.items()})
    for arm in ("direct", "off", "counts", "teacher", "reference", "ignore", "broad"):
        k = ARMS.index(arm)
        np.testing.assert_allclose(
            raw["qwen_scores"][..., k, :],
            raw["gemma_scores"][..., k, :],
            atol=1e-12,
            rtol=0,
        )
    for k in ("transfer", "unique"):
        doc[k] = all(doc[n][k] for n in check.MODELS)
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
                    "methods",
                    "families",
                    "rates",
                    "fields",
                    "controls",
                    "gates",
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
