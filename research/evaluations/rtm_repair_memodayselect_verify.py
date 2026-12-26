"""R8590. Verify selected and rejected rereads, actual interventions, and cost."""

import numpy as np
import rtm_repair_memodayselect_data as data
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodayrank_grade import recount
from rtm_repair_memodayscope_math import _compare, _get
from rtm_repair_memodayselect_cost import recount as costs
from rtm_repair_memodayselect_math import check as audit
from rtm_repair_memodayselect_recount import check as choices
from rtm_repair_memodayselect_text import bank


def live(raw, episodes):
    result = {}
    pairs = np.stack(
        [
            _get(episodes, s, (32, 2), integer=True)
            for s in ("test", "wrong", "restored")
        ]
    )
    if (
        (pairs < 0).any()
        or (pairs > 7).any()
        or (pairs[:, :, 0] == pairs[:, :, 1]).any()
        or not np.array_equal(pairs[0], pairs[2])
        or not np.array_equal(pairs[0, :, 0], pairs[1, :, 0])
        or (pairs[0, :, 1] == pairs[1, :, 1]).any()
    ):
        raise ValueError("Expected a changed supplier day and exact restoration")

    row = np.arange(120)
    p, o = row * 256 // 120, row % 32
    if not np.array_equal(_get(raw, "sample", (120,), integer=True), 32 * p + o):
        raise ValueError("Unexpected live prompt or order index")
    # Use the same float32 contrast order as inference for exact tie handling.
    # Score errors above still compare with double-precision subtraction.
    supplier = np.where(raw["selected"], raw["dual"][:, 0], raw["single"][:, 0]) < 0
    days = _get(raw, "values", (3, 256, 8, 8))
    selected = pairs[0, o, supplier[:, p].astype(np.int64)]
    last = days[np.arange(3)[:, None], p, selected]
    expected_live = np.concatenate(
        (raw["firstLogits"][:, None, p], raw["dualLogits"][:, :, p], last[:, None]),
        axis=1,
    )
    result["liveError"], result["liveChanges"] = _compare(
        expected_live, _get(raw, "live", (3, 4, 120, 8))
    )

    # Every prompt has the same source choice across orders. Index all day
    # writes separately for the altered and the restored evidence.
    chosen = np.where(
        supplier[:, None, :, None],
        pairs[None, 1:, None, :, 1],
        pairs[None, 1:, None, :, 0],
    )
    expected_receipt = days[
        np.arange(3)[:, None, None, None], np.arange(256)[:, None], chosen
    ]
    result["receiptError"], result["receiptChanges"] = _compare(
        expected_receipt, _get(raw, "receipt", (3, 2, 256, 32, 8))
    )

    return result


def queues(single, pred, target):
    """Independently index request-specific successes after arrival-order changes."""
    rng = np.random.default_rng(858904)
    result = []
    initial = (pred[:, [1, 1, 1, 21, 21]] == target).sum(-1)
    extra = (pred[:, [16, 16, 16, 17, 17]] == target).sum(-1) - initial
    random = np.random.default_rng(858403).random((32, 8))
    for _ in range(64):
        ids = rng.permutation(256).reshape(32, 8)
        scores = np.abs(single[:, [0, 0, 0, 2, 0]][:, :, ids])
        scores[:, 1] = random
        scores[:, 2] *= -1
        positions = scores.argsort(axis=-1, kind="stable")[..., :2]
        requested = ids[np.arange(32)[:, None], positions]
        gain = np.take_along_axis(extra, requested.reshape(3, 5, 64), axis=-1)
        result.append((initial.sum((0, 2)) + gain.sum((0, 2))) / (8192 * 3))
    return np.stack(result)


def report():
    public, orders, frozen, score = [data.read(n) for n in (8584, 8585, 8588, 8589)]
    train, test = _recover(orders, "train"), _recover(orders, "test")
    t = np.arange(128)
    signs = np.where((t % 2) == (t // 2 % 2), 1, -1)
    np.testing.assert_array_equal(signs, frozen["signs"])
    np.testing.assert_array_equal(orders["trainY"], train.T[(signs < 0).astype(int)])
    ids = {t: i for i, t in enumerate(bank())}
    canonical = np.array([ids[x] for x in public["prompts"]])
    recovered = recount(frozen["prediction"], test, canonical, seed=858903)
    for k, x in recovered.items():
        np.testing.assert_allclose(x, score[k], atol=1e-11, rtol=1e-12, err_msg=k)
    runs = []
    for j, n in enumerate((8586, 8587)):
        raw = data.read(n)
        review = choices(raw, test, signs)
        for k, v in review.items():
            if k in ("single", "dual"):
                np.testing.assert_allclose(
                    v, frozen[k][j], atol=1e-10, rtol=1e-10, err_msg=k
                )
            else:
                np.testing.assert_array_equal(v, frozen[k][j], err_msg=k)
        pred = review["prediction"]
        diagnostic = queues(review["single"], pred, recovered["target"])
        np.testing.assert_allclose(diagnostic, score["queues"][j], atol=1e-12, rtol=0)
        for k, v in costs(raw, recovered["target"], ~review["mismatch"].any(0)).items():
            np.testing.assert_allclose(
                v, score["cost_" + k][j], atol=1e-10, rtol=1e-11, err_msg=k
            )
        result = audit(raw, orders, data.MODELS[j], signs)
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
        out["within"]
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
        "run": 8590,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8584, 8590)],
        "models": data.MODELS,
        "layout": "Confirm fixed queues and alternative arrivals, first and paired margins, SQL states, four sampled model edits, corrections, categorical parity and timing. Exact timing veto is separate from accuracy.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8590, "verify"), *report())
