"""R6282. Independent recurrence, receipt, risk and adoption checks."""

import numpy as np
import rtm_repair_stream_damage as damage

detail = damage.detail
score = detail.score
policy = detail.policy
train = policy.train
data = detail.data
io = data.io
PINS = detail.PINS


def close(a, b, atol=1e-11):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0, equal_nan=False)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def recurrent(b, j, x):
    # NumPy reset and update gates, independent of PyTorch.
    def param(k):
        return b[k][j].astype(float)

    state = np.zeros((len(x), 8))
    forecast = []
    for col in x.T:
        signal = 2.0 * col[:, None] - 1.0
        i = signal @ param("gru.weight_ih_l0").T + param("gru.bias_ih_l0")
        h = state @ param("gru.weight_hh_l0").T + param("gru.bias_hh_l0")
        ri, zi, ni = np.split(i, 3, axis=1)
        rh, zh, nh = np.split(h, 3, axis=1)
        new = np.tanh(ni + sigmoid(ri + rh) * nh)
        state = new + (state - new) * sigmoid(zi + zh)
        forecast.append(sigmoid(state @ param("out.weight").T + param("out.bias")))
    return np.concatenate(forecast, 1)


def controls(a, b, p, i, name):
    n = 6272 + i
    cap = io.load(data.file(n, name), PINS[n])
    v = io.load(data.file(n + 3, "apply-" + name), PINS[n + 3])
    raw = policy.old.margin(cap["logits"][:96].astype(float).reshape(48, 2, 2))
    scaled = raw / np.sqrt((raw[a["family"] < 3] ** 2).mean())
    held = p["held"]
    for s, seed in enumerate(train.SEEDS):
        u = b["probability"][s, 0]
        w = np.stack([u, 1 - u], axis=-1)
        links = cap["signs"][:, :, None, :] * w
        z = np.tanh(scaled)[:, None, None, None] * links
        x = (
            np.concatenate(
                [
                    z,
                    cap["similarity"][:, None, None, :] * links,
                    np.broadcast_to(scaled[:, None, None, None], z.shape[:-1] + (1,)),
                ],
                -1,
            )
            .astype(np.float32)
            .astype(float)
        )

        def param(key, s=s):
            return v[key][s].astype(float)

        close(
            x[held] @ param("ext0_weight").T + param("ext0_bias"),
            v["external"][s, 0, ..., None],
            1e-5,
        )
        hidden = np.tanh(x[held] @ param("ext1_0.weight").T + param("ext1_0.bias"))
        close(
            hidden @ param("ext1_2.weight").T + param("ext1_2.bias"),
            v["external"][s, 1, ..., None],
            1e-5,
        )
        rows, link, bits, chosen = v["fit"][s].T
        if (a["family"][rows] >= 3).any() or hidden.shape[-1] * 7 + 1 > 2 * cap[
            "mlpInput"
        ].shape[-1]:
            raise ValueError("External comparison")
        np.testing.assert_array_equal(b["test"][bits], a["learn_observed"][:, :6])
        train_topic = np.full(48, -1)
        train_topic[a["family"] < 3] = a["train"]
        np.testing.assert_array_equal(
            chosen, train_topic[rows] ^ a["cases"][link, 1 - a["learn_observed"][:, 6]]
        )
        close((links.sum(-1) * raw[:, None, None])[held], p["scores"][i, s, 5])
        for key in ("prefix", "damaged"):
            observed = b["test"].copy()
            if key == "damaged":
                observed[:, -1] = 1 - observed[:, -1]
            close(recurrent(b, s, observed), b[key][s], 1e-6)


def verify(a, b, p, z, y, d, c):
    topic = y["topic"]
    pairs = a["cases"]
    law = damage.check.mass(b["test"])
    close(law, y["law"])
    ref = damage.check.expected(topic, pairs, p["choice"], law)
    close(ref, y["success"])
    close(c["both"].diagonal(), d["ceiling"])
    close(c["scores"][0], c["scores"][2])
    close(c["scores"][0], d["world"][:, :, 0])
    for j in range(2):
        pred = np.where(
            (p["choice"] == j)[..., None, None], pairs[:, j], pairs[:, j, None]
        )
        np.testing.assert_array_equal(pred, z["prediction"][..., j])
    np.testing.assert_array_equal((z["prediction"] == pairs).all(-1), y["correct"])
    risk = ((b["probability"][:, :, :, None] - np.arange(2)) ** 2).reshape(
        2, 6, -1
    ) @ law.reshape(3, -1).T
    close(risk, d["risk"])
    for i, name in enumerate(policy.old.NAMES):
        controls(a, b, p, i, name)
        for s in (0, 1):
            world = ref[i, s].mean((1, 2))
            values = world.mean(-1)
            checks = [
                values[0] - values[4] >= 0.03,
                values[0] - values[8] >= 0.002,
                world[0, 2] - world[8, 2] >= 0.01,
                world[0, 0] - world[8, 0] >= -0.015,
                risk[s, 0].mean() < risk[s, 3].mean(),
                values[0] >= values[5] - 0.005,
            ]
            np.testing.assert_array_equal(checks, d["checks"][i, s])
            local = d["tools"][i, s]
            unique = (
                all(checks)
                and values[0] >= values[5:].max() + 0.01
                and (local[0] >= local[5:].max(0) - 0.02).all()
            )
            if all(checks) != d["passed"][i, s] or unique != d["distinct"][i, s]:
                raise ValueError("Gate discrepancy")


def main():
    saved = []
    for n, m in (
        (6271, data),
        (6274, train),
        (6277, policy),
        (6278, score.probe),
        (6279, score),
        (6280, detail),
        (6281, damage),
    ):
        x = io.load(m.DEST, PINS[n])
        other = m.report()[1]
        if x.keys() != other.keys():
            raise ValueError("Missing field")
        for key, val in x.items():
            if val.dtype.kind == "f":
                close(val, other[key], 1e-6 if n == 6274 else 1e-11)
            else:
                np.testing.assert_array_equal(val, other[key])
        saved.append(x)
    verify(*saved)
    print(
        "Verified",
        saved[2]["choice"].size,
        "decisions. Passed",
        saved[-2]["passed"].sum(),
        "unique",
        saved[-2]["distinct"].sum(),
    )


if __name__ == "__main__":
    main()
