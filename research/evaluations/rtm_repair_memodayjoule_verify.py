"""R8613. Verify the first seed, energy endpoints and stricter per-block criterion."""

import numpy as np
import rtm_repair_memodayjoule_data as data
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodaygain_text import bank
from rtm_repair_memodayjoule_cost import recount
from rtm_repair_memodayscope_score import stack


def validate(raw, ref, j):
    result = np.zeros((2, 4), dtype=np.int64)
    for a, col in enumerate((0, 10, 22, 17 if j else 24)):
        for i, o in enumerate(raw["timedOrder"].flat):
            idx = (i // 8, a, i % 8)
            result[0, a] += raw["timedPred"][idx] != ref["prediction"][j, 0, col, i, o]
            result[1, a] += raw["timedMask"][idx] != ref["mask"][j, 0, col, i]
    return result


def audit(cost):
    wins = np.zeros((4, 3), bool)
    flag = np.zeros(3, bool)
    change = np.zeros((2, 3))
    hits = cost["hits"]
    sec = cost["wallSum"]
    joules = cost["joules"]
    for i in range(3):
        other = i + 1
        change[0, i] = 100 * (sec[0] - sec[other]) / sec[other]
        change[1, i] = (
            100
            * (joules[0] * hits[other] - joules[other] * hits[0])
            / (joules[other] * hits[0])
        )
        for b in range(4):
            count = cost["blockHits"][b]
            part = cost["blockJ"][b]
            if min(count[0], count[other]) > 0:
                wins[b, i] = part[0] / count[0] < part[other] / count[other]
        flag[i] = (
            cost["valid"][0]
            and cost["valid"][other]
            and hits[0] >= hits[other]
            and wins[:, i].all()
            and 20 * sec[0] <= 19 * sec[other]
            and 20 * joules[0] * hits[other] <= 19 * joules[other] * hits[0]
        )
    return {"eligible": flag, "lowerByBlock": wins, "deltaPercent": change}


def active_bytes(inputs, name):
    """Descriptive tensor payload if each path keeps only the coefficients it reads."""

    def size(*keys):
        return sum(inputs[name + "_" + key].nbytes for key in keys)

    def priority(k):
        return (
            size("gain_center")
            + inputs[name + "_gain_weight"][k, :, 0].nbytes
            + inputs[name + "_gain_bias"][k, 0].nbytes
        )

    actual = np.array(
        [
            size("single_s0_internal_v", "single_mean_h", "rank", "s0_internal_v")
            + priority(0),
            size(
                "single_s0_linearF_v", "single_mean_final", "s0_linearF_v", "finalMean"
            )
            + priority(2),
            size("gain_center", "gain_direct", "gain_intercept"),
            size("gain_ridgeMean", "gain_ridge")
            if name == "qwen"
            else size("s0_linearF_v", "finalMean"),
        ]
    )
    d = inputs[name + "_finalMean"].size
    np.testing.assert_array_equal(
        actual,
        [100 * d + 32, 64 * d + 32, 32 * d + 8, (16 if name == "qwen" else 8) * d],
    )
    return actual


def report():
    public = data.read(8607)
    episodes = data.prior.read(8601)
    order = _recover(episodes, "test")
    run_inputs = data.read(8608)
    for k in ("test_offers", "test_sku", "test_observed", "test_archive"):
        np.testing.assert_array_equal(run_inputs[k], episodes[k], strict=True)
    index = {t: i for i, t in enumerate(bank())}
    which = np.array([index[x] % 4 in (1, 2) for x in public["prompts"]])
    target = order.T[which.astype(int)]
    np.testing.assert_array_equal(target, data.prior.read(8605)["target"])
    ref = data.prior.read(8604)
    frozen = data.read(8611)
    score = data.read(8612)
    checks = []
    for j, n in enumerate((8609, 8610)):
        raw = data.read(n)
        mismatch = validate(raw, ref, j)
        valid = (mismatch == 0).all(0)
        np.testing.assert_array_equal(mismatch, frozen["mismatch"][j])
        np.testing.assert_array_equal(valid, frozen["valid"][j])
        old = data.prior.read(8602 + j)
        np.testing.assert_array_equal(raw["timedOrder"], old["timedOrder"])
        # Compare overlapping readers' token counts and backbone launches.
        for k in ("tokenCount", "forwards"):
            np.testing.assert_array_equal(
                raw[k][:, [0, 1, 3]], old[k][:, [0, 1, 2 if j else 3]]
            )
        row = recount(raw, target, valid)
        rebuilt = {**row, **audit(row)}
        assert set(rebuilt) == set(score)
        for k, x in rebuilt.items():
            np.testing.assert_allclose(
                x, score[k][j], atol=1e-10, rtol=1e-11, err_msg=k
            )
        checks.append(
            {
                "activeBytes": active_bytes(run_inputs, data.MODELS[j]),
                "valid": valid,
                "eligible": rebuilt["eligible"],
                "mismatch": mismatch,
                "counterMJ": np.diff(raw["mJ"], axis=-1).sum((0, 2)),
            }
        )
    return {
        "run": 8613,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8601, 8602, 8603, 8604, 8605, *range(8607, 8613))
        ],
        "models": data.MODELS,
        "layout": "Reconstruct SQL days, canonical prompt polarity, seed parity and all resource ratios from chronological block readings.",
    }, stack(checks)


if __name__ == "__main__":
    data.io.save(data.file(8613, "verify"), *report())
