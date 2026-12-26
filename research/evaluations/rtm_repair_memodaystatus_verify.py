"""R8663. Derive ground truth, conditional day choices and timing independently."""

import numpy as np
import rtm_repair_memodaystatus_data as data
from rtm_repair_memodaystatus_check import inspect_trace
from rtm_repair_memodaystatus_cost import recount as time_recount
from rtm_repair_memodaystatus_grade import recount
from rtm_repair_memodaystatus_sql import generate


def restore(raw, locked, ep, hid, i):
    s = hid["status"]
    code = 2 * s[..., 0] + s[..., 1]
    stale = np.where(
        (hid["oldChannel"] == hid["newChannel"])[:, None],
        code,
        2 * s[..., 1] + s[..., 0],
    )
    exchanged = 2 * s[..., 1] + s[..., 0]
    scores = raw["score"]
    reader = [scores, raw["direct"]]
    for coef in (*locked["hidden"][i], *locked["text"]):
        a, b = coef.T
        z = np.column_stack((a + b, a - b, b - a, -a - b))
        reader.append(np.broadcast_to(z, scores.shape))
    guess = locked["prediction"][i]
    dates = ep["dates"]
    for arm in range(13):
        if arm == 6:
            expected = np.broadcast_to(
                raw["off"].argmax(1)[None, :, None, None], guess[:, arm].shape
            )
        else:
            idx = {8: stale, 9: np.zeros_like(code), 10: exchanged}.get(arm, code)
            z = reader[arm] if arm < 6 else scores
            choice = np.take(z, idx, axis=-1) < 0
            expected = dates[np.arange(32)[:, None], choice.astype(int)]
            if arm in (0, 8, 9, 10, 11):
                values = raw["values"].argmax(-1).reshape(3, 256, 1, 8)
                expected = np.take_along_axis(values, expected, axis=-1)
        np.testing.assert_array_equal(guess[:, arm], expected)


def verify(config, first, seed, rebuild):
    ep, locked, score = [config.read(first + i) for i in (1, 4, 5)]
    public, hid = generate(seed + 1, 32)
    for k in public:
        np.testing.assert_array_equal(public[k], ep[k])
    if ep["calls"] != 224:
        raise ValueError("Unexpected diagnostic budget")
    state = hid["status"]
    conditions = np.stack(
        [state[..., 0], 1 - state[..., 0], state[..., 1], 1 - state[..., 1]]
    )
    target = np.tile(ep["dates"][np.arange(32)[:, None], conditions], (64, 1, 1))
    perm = np.random.default_rng(seed).permutation(256)
    panel = np.empty_like(locked["prediction"])
    panel[:, :, :, perm] = locked["prediction"]
    for k, v in recount(panel, target, state).items():
        np.testing.assert_allclose(score[k], v, rtol=0, atol=1e-12, err_msg=k)
    rows = []
    for i in range(2):
        raw = config.read(first + 2 + i)
        correction = rebuild(raw, locked, ep, hid, i)
        check = inspect_trace(raw, ep, correction)
        cost = time_recount(raw, locked["prediction"][i, 0, :13], target[perm])
        for k, v in cost.items():
            np.testing.assert_allclose(
                score["cost_" + k][i], v, rtol=1e-10, atol=1e-10, err_msg=k
            )
        check["valid"] &= bool(cost["valid"]) and np.array_equal(
            panel[i, :, 0], panel[i, :, 11]
        )
        rows.append(check)
    out = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    for k in ("currentBenefit", "unique", "faster"):
        out[k] = score[k] & out["valid"]
    return out


def report():
    out = verify(data, 8657, 865701, restore)
    return {
        "run": 8663,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8658, 8663)],
        "layout": "Every arm reconstructed from state flags and source scores, all targets and timings recounted. Live and replayed logits compared independently.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8663, "verify"), *report())
