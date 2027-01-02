"""R8694. Audit query counts, feature construction, day recovery and timing gates."""

import numpy as np
import rtm_repair_memodayfresh_data as data
from rtm_repair_memodayfresh_front import Front
from rtm_repair_memodayfresh_stats import recount
from rtm_repair_memodayfresh_text import fit, predict
from rtm_repair_memodayprofile_data import schedule
from rtm_repair_memodaystatus_check import _decode
from rtm_repair_memodaysubject_swap import _exchange


def report():
    x, ep, p, score = [data.read(n) for n in (8688, 8689, 8692, 8693)]
    order = x["order"]
    rng = np.random.default_rng(865704)
    np.testing.assert_array_equal(order, rng.permutation(np.arange(256) % 128))
    np.testing.assert_array_equal(x["plan"], schedule(rng, 128)[:32])
    i = np.arange(256)
    account = order // 4
    with Front(x, ep) as front:
        sentences, signs, days = front.fetch(i, order)
        if front.calls != 768:
            raise AssertionError("SQL budget mismatch")
    np.testing.assert_array_equal(sentences, x["test"])
    np.testing.assert_array_equal(days, ep["dates"][account])
    channel = _decode(ep)[order]
    current = np.column_stack((channel // 2, channel % 2))
    flags = ep["histFlags"][i, account]
    keep = ep["histDates"][i, account, 0] == ep["histDay"][i, account]
    np.testing.assert_array_equal(
        signs, np.where((flags == current) == keep[:, None], 1, -1)
    )
    rule = data.prior.permutation() % 4
    target = days[i, (current[i, rule // 2] != rule % 2).astype(int)]
    np.testing.assert_array_equal(score["target"], target)
    head = fit(x["train"], x["trainSwap"], ep["y"])
    swapped = [_exchange(s) for s in sentences]
    margin = predict(head, sentences, swapped)
    reference = data.prior.read(8685)
    gap = float(np.abs(margin - reference["role"][0, 0]).max())
    if gap > 1e-10:
        raise AssertionError("Different text regression")
    valid, passed = [], []
    for j in range(2):
        raw = data.read(8690 + j)
        np.testing.assert_array_equal(raw["calls"], (32 + 4) * 8 * 3 * np.ones(4))
        old = reference["prediction"][j, 0].reshape(17, 256, 128)
        expected = np.stack([old[k, i, order] for k in (0, 7, 16, 13)])
        np.testing.assert_array_equal(p["expected"][j], expected)
        np.testing.assert_array_equal(
            p["observed"][j], np.concatenate(raw["timedPred"], axis=1)
        )
        stats = recount(raw, expected, target)
        for k, v in stats.items():
            np.testing.assert_allclose(score[k][j], v, rtol=1e-12, atol=1e-10)
        ok = stats["mismatch"] == 0
        valid.append(ok)
        winners = []
        for k in (1, 2, 3):
            winners.append(
                ok[0]
                and ok[k]
                and stats["interval"][k - 1, 1] < 1
                and stats["correctPerSecond"][0] > stats["correctPerSecond"][k]
                and stats["batchMs"][0, 1] <= stats["batchMs"][k, 1]
                and stats["incrementMiB"][0] <= stats["incrementMiB"][k]
            )
        passed.append(winners)
    np.testing.assert_array_equal(p["valid"], valid)
    np.testing.assert_array_equal(score["passed"], passed)
    np.testing.assert_array_equal(score["efficient"], np.all(passed, axis=1))
    return {
        "run": 8694,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8685, *range(8688, 8694))],
        "arms": data.ARMS,
        "layout": "Replay raw SQL signs and labels, training character rule, reference days, timing gates and paired intervals. Measured calls per arm exclude warmup.",
    }, {
        "valid": np.asarray(valid),
        "efficient": np.all(passed, axis=1),
        "textError": np.asarray(gap),
        "measuredCalls": np.asarray(768),
    }


if __name__ == "__main__":
    data.io.save(data.file(8694, "verify"), *report())
