"""R6131. Independent projection, calibration, state, intervention and gate audits."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_group_detail as detail
import rtm_repair_group_geometry as geometry

score = detail.score
plan = detail.plan
PINS = plan.PINS
io = plan.io
data = plan.data


def check_features(i, name, a):
    parts = []
    for _, _, start, tag in data.SOURCES:
        raw = io.load(plan.file(start + i, tag + name), PINS[start + i])
        ids = raw["reverse"][:-48].reshape(-1, 6, 2)
        whole, groups = geometry.reconstruct(raw["mlpInput"][ids])
        parts.append(np.column_stack((whole.ravel(), groups.reshape(-1, 8))))
    diff = abs(np.concatenate(parts) - a[name][:, 1:])
    if diff.max() > 1e-6:
        raise ValueError("Group projection mismatch")
    return diff.max()


def reader(i, name, v):
    params = io.load(plan.file(6125 + i, "group-" + name), PINS[6125 + i])
    for k in ("states", "logits"):
        np.testing.assert_array_equal(params[k][0], params[k][-1])
    np.testing.assert_allclose(
        np.linalg.norm(params["directions"], axis=1), 1, atol=1e-6
    )
    raw = params["score"]
    rms = np.sqrt((raw[:, :32] ** 2).mean(1))
    rms[rms < 1e-7] = 1
    step = v["slope"][i] * rms
    w = raw[:, 32:48] / rms[:, None]
    labels = data.data.base.schedule()[8:12].ravel() < 2
    p = 1 / (1 + np.exp(-np.clip(w * step[:, None], -700, 700)))
    grad = ((p - labels) * w).mean(1) + 0.001 * step
    if (grad < -1e-8).any() or (abs(grad * step) > 1e-8).any():
        raise ValueError("Incorrect slope")
    test = 1 / (1 + np.exp(-np.clip(raw[:, 48:] * v["slope"][i, :, None], -700, 700)))
    np.testing.assert_allclose(
        test.reshape(7, 36, 4), v["prob"][i, 8:], atol=1e-12, rtol=0
    )


def main():
    mods = [
        (6124, data),
        (6127, plan),
        (6128, score.actions),
        (6129, score),
        (6130, detail),
    ]
    for n, mod in mods:
        replay.compare(mod.DEST, PINS[n], mod.report()[1])
    a, v, raw, z, _ = (io.load(mod.DEST, PINS[n]) for n, mod in mods)
    gaps = []
    for i, name in enumerate(data.data.MODELS):
        gaps.append(check_features(i, name, a))
        reader(i, name, v)
    for prefix, field in (("", "buy"), ("fixed_", "fixed")):
        expected = np.where(v[field], z["target"], v["prob"] >= 0.5)
        np.testing.assert_array_equal(raw[prefix + "fix"] == 0, expected)
        np.testing.assert_array_equal(
            raw[prefix + "probe"] == "", (v[field] & z["target"]).any(-1)
        )
        np.testing.assert_array_equal(raw[prefix + "exact"], expected == z["target"])
    print(
        "Group projection gap",
        max(gaps),
        "inspections",
        2 * raw["probe"].size,
        "repairs",
        2 * raw["exact"].size,
    )
    print(
        "Improvement",
        z["improved"],
        "group specificity",
        z["specific"],
        "unique",
        z["unique"],
    )


if __name__ == "__main__":
    main()
