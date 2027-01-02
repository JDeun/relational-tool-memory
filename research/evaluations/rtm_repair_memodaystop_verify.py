"""R8620. Verify selected and rejected rereads, actual interventions, and cost."""

import numpy as np
import rtm_repair_memodaystop_data as data
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodaygain_math import check as refit
from rtm_repair_memodayselect_math import check as audit
from rtm_repair_memodayselect_verify import live
from rtm_repair_memodaystop_cost import recount as costs
from rtm_repair_memodaystop_grade import recount
from rtm_repair_memodaystop_recount import check as choices
from rtm_repair_memodaystop_text import bank


def queues(utility, pred, target):
    rng = np.random.default_rng(861904)
    first = (pred[:, 1] == target).sum(-1)
    gain = (pred[:, 16] == target).sum(-1) - first
    out = []
    for _ in range(64):
        ids = rng.permutation(256).reshape(32, 8)
        order = np.argsort(-utility[:, 0, :, 0][:, ids], axis=2, kind="stable")
        two = ids[np.arange(32)[:, None], order[:, :, :2]].reshape(3, 64)
        extra = np.take_along_axis(gain, two, axis=1)
        above = np.take_along_axis(utility[:, 0, :, 0], two, axis=1) > 0.30
        out.append(
            [
                (first.sum() + extra[above].sum()) / (8192 * 3),
                (first.sum() + extra.sum()) / (8192 * 3),
                above.sum() / 3,
            ]
        )
    return np.array(out)


def accounting(pred, mask, utility, target):
    result = {"rechecked": np.count_nonzero(mask, axis=-1)}
    for key in ("bucketSize", "wouldFix", "wouldBreak", "batches", "netEstimate"):
        result[key] = np.zeros(
            (3, 3), dtype=float if key == "netEstimate" else np.int64
        )
    for i in range(3):
        counts = mask[i, 0].reshape(32, 8).sum(1)
        result["batches"][i] = np.bincount(counts, minlength=3)
        for k, (a, b) in enumerate(((1, 0), (0, 24), (24, 16))):
            before = pred[i, a] == target
            after = pred[i, b] == target
            diff = mask[i, b] ^ mask[i, a]
            result["bucketSize"][i, k] = diff.sum()
            result["wouldFix"][i, k] = np.count_nonzero(after & ~before)
            result["wouldBreak"][i, k] = np.count_nonzero(before & ~after)
            result["netEstimate"][i, k] = utility[i, 0, diff, 0].sum()
    return result


def report():
    public, orders, frozen, score = [data.read(n) for n in (8614, 8615, 8618, 8619)]
    train, test = _recover(orders, "train"), _recover(orders, "test")
    t = np.arange(128)
    signs = np.where((t % 2) == (t // 2 % 2), 1, -1)
    np.testing.assert_array_equal(signs, frozen["signs"])
    np.testing.assert_array_equal(orders["trainY"], train.T[(signs < 0).astype(int)])
    ids = {t: i for i, t in enumerate(bank())}
    canonical = np.array([ids[x] for x in public["prompts"]])
    recovered = recount(frozen["prediction"], test, canonical)
    for k, x in recovered.items():
        np.testing.assert_allclose(x, score[k], atol=1e-11, rtol=1e-12, err_msg=k)
    runs = []
    for j, n in enumerate((8616, 8617)):
        raw = data.read(n)
        fit = refit(raw, orders, data.MODELS[j], frozen["single"][j])
        for k in ("utility", "direct"):
            np.testing.assert_allclose(
                fit[k], frozen[k][j], atol=1e-9, rtol=0, err_msg=k
            )
        np.testing.assert_allclose(
            raw["estimate"], fit["utility"][:, 0, :, 0], atol=1e-9, rtol=0
        )
        review = choices(raw, test, signs, fit["utility"], fit["direct"])
        for k, v in review.items():
            if k in ("single", "dual"):
                np.testing.assert_allclose(
                    v, frozen[k][j], atol=1e-10, rtol=1e-10, err_msg=k
                )
            else:
                np.testing.assert_array_equal(v, frozen[k][j], err_msg=k)
        pred = review["prediction"]
        diagnostic = queues(fit["utility"], pred, recovered["target"])
        np.testing.assert_allclose(diagnostic, score["queues"][j], atol=1e-12, rtol=0)
        for k, v in costs(raw, recovered["target"], ~review["mismatch"].any(0)).items():
            np.testing.assert_allclose(
                v, score["cost_" + k][j], atol=1e-10, rtol=1e-11, err_msg=k
            )
        for k, v in accounting(
            pred, review["mask"], fit["utility"], recovered["target"]
        ).items():
            np.testing.assert_allclose(v, score[k][j], atol=1e-9, rtol=0, err_msg=k)
        result = audit(raw, orders, data.MODELS[j], signs)
        result.update(gainFitError=fit["fitError"], gainWithin=fit["within"])
        result.update(live(raw, orders))
        runs.append(result)
    out = {k: np.stack([row[k] for row in runs]) for k in runs[0]}
    np.testing.assert_array_equal(
        score["finalErrors"],
        score["sourceErrors"] - score["writeFix"] + score["writeBreak"],
    )
    np.testing.assert_array_equal(score["mismatch"], frozen["mismatch"])
    out["consistent"] = (
        out["gainWithin"]
        & out["within"]
        & (score["restoreError"] == 0).all(1)
        & (score["disabledMax"] == 0).all(1)
        & (out["liveError"] < 0.003).all((1, 2))
        & (out["liveChanges"] == 0).all((1, 2))
        & (out["receiptError"] < 0.003).all((1, 2))
        & (out["receiptChanges"] == 0).all((1, 2))
    )
    out["candidate"] = out["consistent"] & recovered["eligible"]
    out["timingValid"] = score["cost_valid"] & out["consistent"][:, None]
    conservative = []
    for j in range(2):
        row = score["cost_joules"][j]
        hits = score["cost_hits"][j]
        ms = score["cost_wallSum"][j]
        conservative.append(
            recovered["nonInferior"][j]
            and score["cost_valid"][j, 0]
            and score["cost_valid"][j, 3]
            and score["bucketSize"][j, :, 1].sum() >= 0.2 * 192
            and 20 * row[0] * hits[3] <= 19 * row[3] * hits[0]
            and 20 * ms[0] <= 19 * ms[3]
        )
    np.testing.assert_array_equal(score["saves"], conservative)
    out["useStopping"] = out["consistent"] & conservative
    return {
        "run": 8620,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8614, 8620)],
        "models": data.MODELS,
        "layout": "Confirm variable budgets and alternative arrivals, first and paired margins, SQL states, four sampled model edits, corrections, categorical parity and timing. Stopping and internal advantage have separate gates.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8620, "verify"), *report())
