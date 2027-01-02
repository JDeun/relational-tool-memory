"""R8676. Reconstruct receipt decisions and resample groups by explicit indexing."""

import numpy as np
import rtm_repair_memodayprior_data as data
from rtm_repair_memodayhazard_math import verify_intervals
from rtm_repair_memodayprior_math import blind, verify_masks
from rtm_repair_memodayprior_service import generate
from rtm_repair_memodaystatus_grade import recount
from rtm_repair_memodaystatus_sql import generate as states


def confirm_split(lock, score):
    ep = data.prior.read(8668)
    y = data.prior.read(8672)["target"]
    flags = states(866702, 32)[1]["status"]
    order = data.prior.permutation()
    pred = lock["prediction"]
    rates = blind(pred, y[order], flags, ep["histFlags"])
    np.testing.assert_array_equal(score["split"][..., :14], rates)
    controls = []
    choose = ep["histDay"] != ep["histDates"][..., 0]
    for feature in (0, 1):
        src = choose[..., None] ^ (
            flags[..., feature] != ep["histFlags"][..., feature, None]
        )
        controls.append(ep["dates"][np.arange(32)[:, None], src.astype(int)])
    test = np.concatenate(
        (pred[:, :, :1], np.broadcast_to(np.stack(controls), (2, 3, 2, 256, 32, 4))),
        axis=2,
    )
    compare = recount(test[:, :, :, order.argsort()], y, flags)
    np.testing.assert_array_equal(compare["rate"][:, :, 1:], score["blindRate"])
    np.testing.assert_array_equal(compare["rate"][:, 0, 1:], np.full((2, 2), 0.75))
    for k, ref in (("delta", "blindGap"), ("interval", "blindCI")):
        np.testing.assert_allclose(compare[k], score[ref], rtol=0, atol=1e-12)


def days(x, truth):
    p = x["prompt"]
    rule = data.prior.permutation()[p] % 4
    answer = np.where(rule // 2 == 0, truth[..., 0], truth[..., 1]) != rule % 2
    return answer.astype(int)


def verify_one(i, x, obs, lock, raw, est):
    p = x["prompt"].ravel()
    a = x["prior"].reshape(-1, 2)
    b = x["current"].reshape(-1, 2)
    idx = np.arange(len(p))
    dates = x["dates"].reshape(-1, 2)
    for arm in range(9):
        actual = obs[arm if arm < 5 else 0].ravel()
        old = np.where(actual == -1, x["receipt"].ravel(), actual)
        err = old != x["offers"][..., 0].ravel()
        bits = (a ^ b) ^ err[:, None]
        code = bits[:, 0] * 2 + bits[:, 1]
        if arm < 5:
            chosen = (raw["score"][:, p, code] < 0).astype(int)
            written = dates[idx, chosen]
            guess = raw["values"][np.arange(3)[:, None], p, written].argmax(-1)
        else:
            if arm in (5, 6):
                w = lock["text"][0] if arm == 5 else lock["hidden"][i, 1]
                table = w @ np.array([[1, 1, -1, -1], [1, -1, 1, -1]])
                src = (table[p, code] < 0).astype(int)
            else:
                src = bits[idx, lock["subject"][p]] if arm == 7 else bits[:, 0]
            guess = np.broadcast_to(dates[idx, src], (3, len(idx)))
        np.testing.assert_array_equal(guess, est[:, arm].reshape(3, -1))


def report():
    x, score = data.read(8674), data.read(8675)
    public, hidden = generate()
    for key in public:
        np.testing.assert_array_equal(public[key], x[key])
    mask = verify_masks(x)
    np.testing.assert_array_equal(mask, x["mask"])
    np.testing.assert_array_equal(mask.sum((2, 3)), score["calls"])
    obs = score["observed"]
    h = days(x, x["prior"])
    offers = x["offers"]
    np.testing.assert_array_equal(
        hidden["correct"], np.where(h == 0, offers[..., 0], offers[..., 1])
    )
    repaired = (h ^ hidden["error"]) == 0
    np.testing.assert_array_equal(
        obs, np.where(mask, np.where(repaired, offers[..., 0], offers[..., 1]), -1)
    )
    target = np.where(
        days(x, x["current"]) == 0, x["dates"][..., 0], x["dates"][..., 1]
    )
    np.testing.assert_array_equal(target, score["target"])
    lock = data.prior.read(8671)
    for i in range(2):
        verify_one(i, x, obs, lock, data.prior.read(8669 + i), score["pred"][i])
    confirm_split(lock, score)
    hits = score["pred"] == target
    rate = hits.sum((1, 4, 5)).transpose(0, 2, 1) / (3 * 4096)
    ci = verify_intervals(hits)
    delta = rate[:, :, :1] - rate[:, :, 1:]
    wins = (delta >= np.array([0.01] + [0.02] * 7)) & (ci[..., 0] > 0)
    np.testing.assert_array_equal(wins, score["wins"])
    np.testing.assert_array_equal(rate, score["rate"])
    np.testing.assert_allclose(ci, score["interval"], rtol=0, atol=1e-12)
    return {
        "run": 8676,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8668, 8669, 8670, 8671, 8672, 8674, 8675)],
        "layout": "Recount both subject-blind controls and every recheck path. SQL reports checked against hidden order and noise with no additional probe.",
    }, {
        "intervalError": np.asarray(np.max(np.abs(ci - score["interval"]))),
        "priorErrors": (x["receipt"] != hidden["correct"]).sum((1, 2)),
        "replyErrors": (mask & (obs != hidden["correct"])).sum((2, 3)),
        "priority": wins[:, :, 0],
        "useful": wins[:, :, 1:4].all(2),
        "unique": wins[:, :, 4:].all(2),
    }


if __name__ == "__main__":
    data.io.save(data.file(8676, "verify"), *report())
