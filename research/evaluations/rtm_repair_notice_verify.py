"""R6261. Verify 1-probe decisions, physical output pairs and expected success."""

import numpy as np
import rtm_repair_notice_check as check
import rtm_repair_notice_detail as detail
import rtm_repair_notice_reference as reference

target = detail.target
probe = target.probe
policy = target.policy
data = target.data
io = data.io
PINS = policy.PINS


def close(a, b, eps=1e-10):
    np.testing.assert_allclose(a, b, atol=eps, rtol=0, equal_nan=False)


def verify_controls(z, a):
    x = z["features"].astype(float)
    for j in range(2):
        linear = x @ z["ext0_weight"][j].T + z["ext0_bias"][j]
        h = np.tanh(x @ z["ext1_0.weight"][j].T + z["ext1_0.bias"][j])
        nonlin = h @ z["ext1_2.weight"][j].T + z["ext1_2.bias"][j]
        close(np.stack([linear, nonlin])[..., 0], z["external"][j], 1e-5)
        close(np.linalg.norm(z["directions"][j], axis=-1), 1, 1e-5)
        if 7 * h.shape[-1] + 1 > z["directions"][j].size:
            raise ValueError("More trainable weights in the network comparator")
    x = z["capture_mlpInput"][:144].reshape(72, 2, -1)
    hist = a["history"].copy()
    for trial, flip in ((slice(0, 1), 2), (slice(1, None), 1)):
        hist[:, :, :, trial] = a["history"][:, ::-1, :, trial]
        _, s, _ = reference.features({**a, "history": hist}, x)
        np.testing.assert_array_equal(s, z["signs"][:, np.arange(4) ^ flip])
        hist[:] = a["history"]
        _, s, _ = reference.features({**a, "history": hist}, x)
        np.testing.assert_array_equal(s, z["signs"])
    close(
        z["target"], ((a["train"][:, None, None] == a["cases"]) * [0.65, 0.35]).sum(-1)
    )


def verify_choices(a, p, z, y, d):
    old = a["cases"]
    guesses = z["prediction"]
    for j in (0, 1):
        select = p["choice"] == j
        expected = np.where(select[..., None, None], old[:, j], old[:, j, None])
        np.testing.assert_array_equal(guesses[..., j], expected)
    np.testing.assert_array_equal(y["correct"], (guesses == old).all(-1))
    for f, j, c in np.ndindex(6, 2, 4):
        np.testing.assert_array_equal(
            z["receipts"][f, j, c], z["book"][f, j, old[c, j]]
        )
    proven = check.expected(y["topic"], old, p["choice"])
    close(proven, y["success"])
    held = a["family"] >= 3
    close(proven[..., held, :].mean((-2, -1)), d["pooled"])
    close(
        check.expected(y["topic"], old, y["topic"][:, None] ^ old[:, 0]).mean(),
        0.809375,
    )
    np.testing.assert_array_equal(d["corrected"], p["choice"])
    for i, s in np.ndindex(2, 2):
        score = proven[i, s]
        mean = score[:, held].mean((1, 2))
        by = np.array([score[:, a["family"] == f].mean((1, 2)) for f in (3, 4, 5)])
        close(by.T, d["byTool"][i, s])
        gate = [
            mean[0] >= mean[3] + 0.03 - 1e-12,
            mean[0] >= max(mean[4:]) + 0.01 - 1e-12,
            all(row[0] >= max(row[4:]) - 0.02 - 1e-12 for row in by),
        ]
        np.testing.assert_array_equal(gate, d["checks"][i, s])
        if all(gate) != d["passes"][i, s]:
            raise ValueError("Unexpected decision")


def main():
    saved = []
    for n, m in (
        (6254, data),
        (6257, policy),
        (6258, probe),
        (6259, target),
        (6260, detail),
    ):
        values = io.load(m.DEST, PINS[n])
        rebuilt = m.report()[1]
        if set(values) != set(rebuilt):
            raise ValueError("Columns differ")
        for k, x in values.items():
            if x.dtype.kind == "f":
                close(x, rebuilt[k])
            else:
                np.testing.assert_array_equal(x, rebuilt[k])
        saved.append(values)
    for n, name in enumerate(policy.NAMES, 6255):
        verify_controls(io.load(data.file(n, name), PINS[n]), saved[0])
    verify_choices(*saved)
    print(
        "Verified",
        saved[1]["choice"].size,
        "decisions; passes",
        saved[-1]["passes"].sum(),
    )


if __name__ == "__main__":
    main()
