"""R8606. Verify selected and rejected rereads, actual interventions, and cost."""

import numpy as np
import rtm_repair_memodaygain_data as data
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodaygain_cost import recount as costs
from rtm_repair_memodaygain_grade import recount
from rtm_repair_memodaygain_math import check as refit
from rtm_repair_memodaygain_recount import check as choices
from rtm_repair_memodaygain_text import bank
from rtm_repair_memodayselect_math import check as audit
from rtm_repair_memodayselect_verify import live


def queues(single, utility, pred, target):
    """Independently index request-specific successes after arrival-order changes."""
    rng = np.random.default_rng(860504)
    result = []
    initial = (pred[:, [1, 1, 1, 1, 25, 25]] == target).sum(-1)
    extra = (pred[:, [16, 16, 16, 16, 17, 17]] == target).sum(-1) - initial
    random = np.random.default_rng(860003).random((32, 8))
    gain = -utility[:, 0, :, 0]
    priorities = np.stack(
        (
            gain,
            gain,
            np.abs(single[:, 0]),
            -utility[:, 0, :, 1],
            -utility[:, 2, :, 0],
            gain,
        ),
        axis=1,
    )
    for _ in range(64):
        ids = rng.permutation(256).reshape(32, 8)
        scores = priorities[:, :, ids]
        scores[:, 1] = random
        positions = scores.argsort(axis=-1, kind="stable")[..., :2]
        requested = ids[np.arange(32)[:, None], positions]
        gain = np.take_along_axis(extra, requested.reshape(3, 6, 64), axis=-1)
        result.append((initial.sum((0, 2)) + gain.sum((0, 2))) / (8192 * 3))
    return np.stack(result)


def uniform_pairs(pred, target, canonical):
    """Enumerate two-slot queues shared by policy reversals."""
    from itertools import combinations

    choices = np.array(list(combinations(range(8), 2)))
    idx = canonical.argsort()
    # Policy opposites differ in bit 1, with unchanged language and destination.
    left = idx[np.arange(256) % 4 < 2]
    right = idx[np.arange(256) % 4 >= 2]
    success = pred[:, :, [1, 16]] == target
    totals = []
    for a, b in zip(left, right, strict=True):
        x, y = success[:, :, :, a], success[:, :, :, b]
        if a // 8 == b // 8:
            options = [(int(a % 8 in row), int(b % 8 in row)) for row in choices]
            val = sum((x[:, :, p] & y[:, :, q]).sum((1, 2)) for p, q in options) / 28
        else:
            val = ((3 * x[:, :, 0] + x[:, :, 1]) * (3 * y[:, :, 0] + y[:, :, 1])).sum(
                (1, 2)
            ) / 16
        totals.append(val)
    return np.sum(totals, axis=0) / (3 * 4096)


def report():
    public, orders, frozen, score = [data.read(n) for n in (8600, 8601, 8604, 8605)]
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
    np.testing.assert_allclose(
        (3 * recovered["rate"][:, 0, 1] + recovered["rate"][:, 0, 16]) / 4,
        score["uniform"][:, 0],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        uniform_pairs(frozen["prediction"], recovered["target"], canonical),
        score["uniform"][:, 1],
        atol=1e-12,
        rtol=0,
    )
    runs = []
    for j, n in enumerate((8602, 8603)):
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
        diagnostic = queues(review["single"], fit["utility"], pred, recovered["target"])
        np.testing.assert_allclose(diagnostic, score["queues"][j], atol=1e-12, rtol=0)
        for k, v in costs(raw, recovered["target"], ~review["mismatch"].any(0)).items():
            np.testing.assert_allclose(
                v, score["cost_" + k][j], atol=1e-10, rtol=1e-11, err_msg=k
            )
        for ncol, (arm, before) in enumerate(
            zip((0, 2, 15, 21, 10, 20), (1, 1, 1, 1, 25, 25), strict=True)
        ):
            valid = pred[:, before] == recovered["target"]
            after = pred[:, arm] == recovered["target"]
            for k, ok in (
                ("fixed", after & ~valid),
                ("broken", valid & ~after),
                ("finalWrong", ~after),
                ("singleWrong", ~valid),
            ):
                np.testing.assert_array_equal(
                    ok.sum((1, 2)), score[k][j, :, ncol], err_msg=k
                )
        result = audit(raw, orders, data.MODELS[j], signs)
        result.update(gainFitError=fit["fitError"], gainWithin=fit["within"])
        result.update(live(raw, orders))
        runs.append(result)
    out = {k: np.stack([row[k] for row in runs]) for k in runs[0]}
    np.testing.assert_array_equal(
        score["finalErrors"],
        score["sourceErrors"] - score["writeFix"] + score["writeBreak"],
    )
    np.testing.assert_array_equal(
        score["finalWrong"], score["singleWrong"] - score["fixed"] + score["broken"]
    )
    np.testing.assert_array_equal(score["finalWrong"][:, :, 0], score["finalErrors"])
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
    return {
        "run": 8606,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8600, 8606)],
        "models": data.MODELS,
        "layout": "Confirm fixed queues and alternative arrivals, first and paired margins, SQL states, four sampled model edits, corrections, categorical parity and timing. Exact timing veto is separate from accuracy.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8606, "verify"), *report())
