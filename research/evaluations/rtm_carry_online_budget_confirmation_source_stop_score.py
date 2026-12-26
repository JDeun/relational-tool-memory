"""R5693. Learn a continue/stop head, withholding all odd-depth supervision."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_pair_unknown as old
import rtm_carry_online_budget_confirmation_source_stop_head as head
import rtm_carry_online_budget_confirmation_source_stop_live as live
import torch
from rtm_carry_online_budget_confirmation_source_fusion_score import REVISIONS

trial, source, check = old.trial, old.source, old.check
base = old.base
REG = "09f24d60e010dbd24c26bc7ff7d5acf2891215dd"
LOCK = "c8e29b240f237570b6076c414fe9b839e875c58b5db0d2c6d007cbfd836ca2d9"
LIVE = (
    "fef200cc62c2cad6f944becb968091b01ea225af96313d3276b1b46a6cc7b2fc",
    "0af9f8422a64a331a898840633b2c97c8791dd9882803abf2700216739bbebc1",
)
SEEDS = (569300, 569301, 569302)
PANELS = ("original", "fresh")
FRESH = np.array([0.075, 0.19, 0.32, 0.45, 0.55, 0.68, 0.81, 0.925])
METHODS = (*live.KINDS, "oldOff", "interactionOff", "reverse", "teacher")
PREDICTORS = ("internal", "vote")
GATES = (
    "agreement",
    "close",
    "approximate",
    "adaptive",
    "usesOld",
    "usesInteraction",
    "beatsLearned",
    "beatsTeacher",
)
DEST = check.ROOT / "rtm-autoresearch-5693-confirmation-source-stop_score.json"
RAW = DEST.with_suffix(".npz")
ACTIVE = trial.MASK.copy()
ACTIVE[-1] = False
TRAIN = live.rows()[:, 1] % 2 == 0


def read(index):
    name = old.NAMES[index]
    path = (
        check.ROOT
        / f"rtm-autoresearch-{live.RUN[name]}-confirmation-source-stop_live-{name}.json"
    )
    source.prev.verify(path, LIVE[index])
    doc = json.loads(path.read_text())
    log = doc["live"]
    if (
        log["revision"] != REVISIONS[index]
        or log["backbone"] != name
        or log["ordinary"] != [6, 0]
        or log["calibration"] != 550901
        or log["threads"] != 4
    ):
        raise ValueError("Reader mismatch")
    for key, keys in (
        ("cache", {"hidden", "preMLP", "coefficients", "write"}),
        ("full", {"hidden", "preMLP"}),
        ("off", {"experienceOff", "relationOff"}),
    ):
        for suffix, tol in (("Normalized", 1e-7), ("Raw", 1e-8)):
            x = log[key + suffix]
            if set(x) != keys or not all(0 <= t < tol for t in x.values()):
                raise ValueError("Block mismatch")
    if (
        not 0 <= log["legacy"] < 1e-8
        or len(log["gradient"]) != 4
        or not all(
            0 <= x["relative"] < 1e-5 and min(x["norm"]) > 0
            for x in log["gradient"].values()
        )
    ):
        raise ValueError("Gradient mismatch")
    with np.load(path.with_suffix(".npz")) as v:
        for k, val in {
            "run": live.RUN[name],
            "registration": REG,
            "backbone": name,
            "seed": live.SEED,
            "kinds": live.KINDS,
            "length": live.LENGTH,
        }.items():
            np.testing.assert_array_equal(v[k], val)
            np.testing.assert_array_equal(doc[k], val)
        rows = v["rows"]
        np.testing.assert_array_equal(rows, live.rows())
        length, d, i, j = rows.T
        a, b = (2 * i - 8) / 8, (2 * j - 4 - d) / (4 + d)
        z, w, u = live.encode(rows)
        for key, value in (
            ("oldProjection", w),
            ("recentProjection", u),
            ("writes", z),
        ):
            np.testing.assert_allclose(v[key], value.numpy(), rtol=0, atol=1e-12)
        left = np.column_stack((a, a * a, np.ones(len(i)))) @ v["oldProjection"]
        right = (
            np.column_stack((b, b * b, d / 7, np.log2(length) / 6, np.ones(len(i))))
            @ v["recentProjection"]
        )
        raw = 0.15 * np.tanh(np.stack((left, right), axis=2)) / 0.1
        direct = raw.reshape(len(i), 16)
        features = v["features"]
        if features.shape != (6, len(i), 32) or not np.isfinite(features).all():
            raise ValueError("Incomplete features")
        np.testing.assert_allclose(
            features[:5, :, :16],
            np.broadcast_to(direct, (5, *direct.shape)),
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            features[3, :, 16:],
            np.column_stack((raw.prod(-1), raw.sum(-1) / 2**0.5)),
            rtol=0,
            atol=1e-12,
        )
        recent = features[4].copy()
        recent[:, :16:2] = 0
        np.testing.assert_array_equal(features[5], recent)
        np.testing.assert_array_equal(features[4, :, 16:], 0.0)
        idx = v["donor"]
        expected = rows.copy()
        expected[:, 2] = 8 - i
        np.testing.assert_array_equal(rows[idx], expected)
        np.testing.assert_allclose(features[0, idx], v["opposite"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(features[0], v["restored"], rtol=0, atol=1e-8)
        return features, v["opposite"], v["restored"]


def policies(scores):
    if (
        scores.ndim != 2
        or scores.shape[1] != len(TRAIN)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Missing policy scores")
    out = np.zeros((len(scores), len(trial.LENGTH), *trial.MASK.shape), bool)
    out[:, :, ACTIVE] = scores.reshape(len(scores), len(trial.LENGTH), -1) > 0
    return out


def teaching(v):
    # Freeze only the uniform-prior direct policy. No evaluation-grid
    # probabilities, path costs or future observations enter the head.
    now = trial.blank(v["qwen_stop"][0, -1])[ACTIVE]
    future = v["qwen_farther"][0, -1][:, ACTIVE]
    signed = (now - future).reshape(-1)
    teacher = v["qwen_policy"][0, -1]
    np.testing.assert_array_equal(policies(signed[None])[0], teacher)
    return signed


def fit(catalog, target, seed):
    x, opposite, restored = catalog
    fitted = [head.fit(row, target, TRAIN, seed) for row in x]
    main = fitted[0]
    more = [head.predict(main, row) for row in (x[5], x[4], opposite)]
    predictions = np.stack([p["prediction"] for p in fitted] + more)
    replay = head.predict(main, restored)
    err = float(abs(replay - predictions[0]).max())
    if err > 1e-8 or not np.array_equal(replay > 0, predictions[0] > 0):
        raise ArithmeticError("Failed to restore the original stopping policy")
    actions = policies(np.vstack((predictions, target)))
    correct = (predictions > 0) == (target > 0)
    accuracy = np.stack(
        (correct[:, TRAIN].mean(1), correct[:, ~TRAIN].mean(1)), axis=-1
    )
    shift = (predictions[0] > 0) != (predictions[-1] > 0)
    params = {k: np.stack([p[k] for p in fitted]) for k in main if k != "prediction"}
    params.update(
        prediction=predictions,
        policy=actions,
        accuracy=accuracy,
        restore=np.array(err),
        reverseCount=np.array(shift.sum()),
    )
    return params


def apply_policy(events, actions, rates):
    # Score the same stop masks under two current readers. Timing is independent
    # of both the realized query and the price of the current check.
    weights = np.full(len(rates), 1 / len(rates))
    mass = old.propagate(actions, rates)
    utility = old.latent(events, rates)
    count = np.einsum("alrqh,h,q->alr", mass, old.DEPTH, weights, optimize=True)
    before = np.einsum("alrqh,bhq,q->balr", mass, utility, weights, optimize=True)
    loss = before + count[None] * old.COST[None, None, :, None]
    ref = old.fixed(events, rates).mean((2, 4)) @ old.PRIOR
    baseline = ref[:, :, None] + np.outer(trial.DEPTH, old.COST)
    return {
        "loss": loss,
        "weighted": loss @ old.PRIOR,
        "count": count,
        "fixed": baseline,
    }


def summarize(scores, accuracy):
    loss = scores["weighted"]
    fixed = scores["fixed"].min(2)
    primary = loss[:, :, 0]
    difference = loss - primary[:, :, None]
    avg = difference.mean(-1)
    regret = -difference[:, :, -1]
    gain = fixed - primary
    agreement = accuracy[:, 0, 1] >= 0.90
    close = (regret <= 0.001).all(2)
    approx = agreement[:, None] & close
    adaptive = ((gain >= 0.0001).sum(2) >= 2) & (gain >= -0.0001).all(2)
    uses_old = (avg[:, :, [5, 6]] >= 0.001).all(2)
    interaction = avg[:, :, 7] >= 0.0001
    trained = (avg[:, :, [1, 2, 3, 4]] >= 0.0001).all(2)
    teacher = avg[:, :, -1] >= 0.0001
    flags = np.stack(
        (
            np.broadcast_to(agreement[:, None], close.shape),
            close,
            approx,
            adaptive,
            uses_old,
            interaction,
            trained,
            teacher,
        ),
        axis=-1,
    )
    return {
        "regret": regret.tolist(),
        "gain": gain.tolist(),
        "advantage": avg.tolist(),
        "mean": loss.mean(-1).tolist(),
        "count": (scores["count"] @ old.PRIOR).tolist(),
        "flags": flags.tolist(),
    }, flags


def report():
    torch.set_num_threads(1)
    source.prev.verify(old.DEST, LOCK)
    source.prev.verify(base.old.DEST, base.LOCK)
    cases, y, _ = base.old.inputs()
    doc = {
        "run": 5693,
        "registration": REG,
        "source": LOCK,
        "inputs": LIVE,
        "methods": METHODS,
        "predictors": PREDICTORS,
        "panels": PANELS,
        "gates": GATES,
        "seeds": SEEDS,
        "readerSeeds": old.SEEDS,
        "names": old.NAMES,
        "prior": old.PRIOR.tolist(),
        "length": old.LENGTH.tolist(),
        "rates": trial.old.RATES,
        "fresh": FRESH.tolist(),
        "trainRows": int(TRAIN.sum()),
        "testRows": int((~TRAIN).sum()),
        "axes": {
            "prefix": "backbone_ or backbone_panel_",
            "history": "seed trainedMethod step",
            "prediction": "seed nonteacherMethod row",
            "accuracy": "seed nonteacherMethod (even, odd)",
            "policy": "seed method length depth oldHits totalRecentHits",
            "loss": "seed currentPredictor method length regime",
            "weighted": "seed currentPredictor method length",
            "count": "seed method length regime",
            "fixed": "seed currentPredictor depth length",
            "flags": "seed currentPredictor gate",
            "advantage": "seed currentPredictor method, control minus hidden across lengths",
            "gain": "seed currentPredictor length",
            "regret": "seed currentPredictor length, hidden minus teacher",
        },
    }
    raw = {"rows": live.rows(), "train": TRAIN, "cases": cases}
    tests = []
    with np.load(old.RAW) as v, np.load(base.old.RAW) as g:
        target = teaching(v)
        raw["target"] = target
        for i, name in enumerate(old.NAMES):
            data = read(i)
            fits = []
            panels = {panel: [] for panel in PANELS}
            pair = g[name + "_pair"]
            np.testing.assert_array_equal(pair, base.old.catalog(i, cases))
            for s, seed in enumerate(SEEDS):
                f = fit(data, target, seed)
                fits.append(f)
                events = {n: old.events(pair[s], y, n)[[0, -1]] for n in old.SIZES}
                for panel, rates in zip(PANELS, (trial.RATES, FRESH), strict=True):
                    panels[panel].append(apply_policy(events, f["policy"], rates))
                print(name, seed, flush=True)
            fitted = {k: np.stack([x[k] for x in fits]) for k in fits[0]}
            raw.update({name + "_" + k: x for k, x in fitted.items()})
            doc[name] = {
                "accuracy": fitted["accuracy"].tolist(),
                "restore": fitted["restore"].tolist(),
                "reverseCount": fitted["reverseCount"].tolist(),
            }
            for panel, batch in panels.items():
                scores = {k: np.stack([b[k] for b in batch]) for k in batch[0]}
                if panel == PANELS[0]:
                    ref = v[name + "_shared"][:, [0, -1]]
                    np.testing.assert_allclose(
                        scores["loss"][:, :, -1], ref, rtol=0, atol=1e-12
                    )
                    if (scores["weighted"] < v["lower"] - 1e-12).any():
                        raise ArithmeticError("Below known-law bound")
                doc[name][panel], flags = summarize(scores, fitted["accuracy"])
                tests.append(flags)
                scores["flags"] = flags
                raw.update({name + "_" + panel + "_" + k: x for k, x in scores.items()})
    for i, key in enumerate(PREDICTORS):
        doc[key] = dict(
            zip(GATES, np.stack(tests)[:, :, i].all((0, 1)).tolist(), strict=True)
        )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "source",
            "registration",
            "inputs",
            "seeds",
            "readerSeeds",
            "length",
            "panels",
            "methods",
            "predictors",
            "names",
            "prior",
            "rates",
            "fresh",
            "gates",
        ),
    )
