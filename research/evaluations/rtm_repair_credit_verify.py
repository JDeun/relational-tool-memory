"""R6270. Check held-credit decisions against native responses and exact risks."""

import numpy as np
import rtm_repair_credit_counter as counter

detail = counter.detail
score = detail.score
probe = score.probe
policy = detail.policy
data = detail.data
io = data.io
PINS = data.PINS


def close(a, b, atol=1e-11):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol, equal_nan=False)


def controls(a, b, i, name):
    v = io.load(data.file(i + 6263, name), PINS[i + 6263])
    cap = io.load(data.notice.file(i + 6255, name), PINS[i + 6255])
    q = b["predictions"].copy()
    np.testing.assert_array_equal(
        data.counts(q[..., ::-1], b["receipts"]), 6 - b["counts"]
    )
    np.testing.assert_array_equal(data.counts(q, b["receipts"]), b["counts"])
    recent = (b["counts"][a["family"]] + 1) / 8
    weights = np.stack([recent, 1 - recent], -1)
    close(v["credit"], weights)
    original = policy.old.margin(
        cap["capture_logits"][:96].astype(np.float64).reshape(48, 2, 2)
    )
    train = a["family"] < 3
    raw = original / np.sqrt((original[train] ** 2).mean())
    expected = (
        np.tanh(raw)[:, None, None, None] * cap["signs"][:, :, None] * weights[:, None]
    )
    close(expected, v["signals"])
    close(v["features"][..., :2], expected, 1e-6)
    targets = (
        ((a["train"][:, None, None] == a["cases"])[:, :, None, :])
        * weights[train][:, None, b["train"]]
    ).sum(-1)
    for j in (0, 1):
        close(v["targets"][j], targets.ravel())
        close(np.linalg.norm(v["directions"][j], axis=-1), 1, 1e-5)
        x = v["features"].astype(float)
        linear = x @ v["ext0_weight"][j].T + v["ext0_bias"][j]
        hidden = np.tanh(x @ v["ext1_0.weight"][j].T + v["ext1_0.bias"][j])
        nonlinear = hidden @ v["ext1_2.weight"][j].T + v["ext1_2.bias"][j]
        close(np.stack([linear, nonlinear])[..., 0], v["external"][j], 1e-5)
        if hidden.shape[-1] * 7 + 1 > v["directions"][j].size:
            raise ValueError("Larger external model")


def gates(choice, success, d, i, j):
    avg = success.mean((-3, -2, -1))
    tool = success.reshape(12, 3, 8, 4, 4).mean((-3, -2, -1))
    close(d["pooled"][i, j], avg)
    close(d["byTool"][i, j], tool)
    conflict = choice[0, :, 1:3]
    rate = (conflict[..., :2] != conflict[..., 3:1:-1]).mean()
    close(rate, d["switch"][i, j, 0])
    gains = [
        (success[0, ..., :2] - success[7, ..., :2]).mean(),
        (success[0, ..., 2:] - success[8, ..., 2:]).mean(),
    ]
    close(gains, d["sourceGains"][i, j])
    tests = [
        avg[0] - avg[5] >= 0.03,
        avg[0] - avg[4] >= 0.03,
        avg[0] - avg[6] >= -0.005,
        rate >= 0.9,
        min(gains) >= 0.03,
    ]
    distinct = (
        all(tests)
        and avg[0] >= max(avg[6:]) + 0.01
        and (tool[0] >= tool[6:].max(0) - 0.02).all()
    )
    if all(tests) != d["passed"][i, j] or distinct != d["distinct"][i, j]:
        raise ValueError("Wrong decision")


def main():
    cached = []
    for n, m in (
        (6262, data),
        (6265, policy),
        (6266, probe),
        (6267, score),
        (6268, detail),
        (6269, counter),
    ):
        saved = io.load(m.DEST, PINS[n])
        rebuilt = m.report()[1]
        if saved.keys() != rebuilt.keys():
            raise ValueError("Fields changed")
        for k, x in saved.items():
            if x.dtype.kind == "f":
                close(x, rebuilt[k])
            else:
                np.testing.assert_array_equal(x, rebuilt[k])
        cached.append(saved)
    b, p, z, v, d, c = cached
    a = io.load(data.notice.DEST, PINS[6254])
    labels = io.load(score.old.DEST, PINS[6259])
    case = a["cases"]
    for j in range(2):
        correct = np.where(
            (p["choice"] == j)[..., None, None], case[:, j], case[:, j, None]
        )
        np.testing.assert_array_equal(correct, z["prediction"][..., j])
    np.testing.assert_array_equal(v["correct"], (z["prediction"] == case).all(-1))
    success = counter.check.expected(labels["topic"], case, p["choice"], b["hold"])
    close(success, v["success"])
    held = np.concatenate([np.flatnonzero(a["family"] == f) for f in (3, 4, 5)])
    for i, name in enumerate(policy.old.NAMES):
        controls(a, b, i, name)
        for j in range(2):
            gates(p["choice"][i, j][:, held], success[i, j][:, held], d, i, j)
    close(c["mean"][:, :, 0], c["mean"][:, :, 2])
    print(
        "Verified",
        success.size,
        "decisions, held",
        success[:, :, :, held].size,
        "improved",
        d["passed"].sum(),
        "distinct",
        d["distinct"].sum(),
    )


if __name__ == "__main__":
    main()
