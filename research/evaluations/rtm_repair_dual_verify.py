"""R6355. Rebuild question features, marginal probabilities and external controls."""

import numpy as np
import rtm_repair_dual_score as score

io = score.io
PINS = score.PINS
policy = score.policy
data = score.data
DEST = data.file(6355, "verify")


def margin(v):
    return ((v[..., 0, 0] - v[..., 0, 1]) - (v[..., 1, 0] - v[..., 1, 1])) / 2


def features(a, v, dev):
    family = a["dev_family" if dev else "family"]
    n = len(family)

    def split(k):
        values = v[k].astype(float)
        if dev:
            both = values[:384].reshape(n, 2, 2, -1)
            focus, defer = both[:, 0], both[:, 1]
            past = values[384:480]
        else:
            focus = values[:96].reshape(n, 2, -1)
            defer = values[144:240].reshape(n, 2, -1)
            past = values[96:144]
        return focus, defer, past.reshape(-1, 2, 2, 2, values.shape[-1])[family]

    first, second, old = split("logits")
    f, d, prior = split("mlpInput")
    m = margin(old)
    raw = margin(first)[:, None]
    x = raw - m.mean(-1)
    y = np.broadcast_to((raw - margin(second)[:, None]) / 2, x.shape)
    g = (m[..., 0] - m[..., 1]) / 2
    past = prior.mean(-2)

    def project(h):
        distances = ((past - h.mean(1)[:, None, None]) ** 2).sum(-1)
        scale = ((past[:, :, 0] - past[:, :, 1]) ** 2).sum(-1).clip(min=1e-12)
        return np.tanh((distances[:, :, 1] - distances[:, :, 0]) / scale)

    p = project(f)
    q = project(d)
    return np.stack([x, y, p, (p - q) / 2, x * g, y * g], -1), (f - d).mean(1)


def primal(train, test, topic):
    mean = train.mean(0)
    x = train - mean
    penalty = np.linalg.norm(x) ** 2 / len(x)
    beta = np.linalg.solve(
        x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (1 - 2 * topic)
    )
    return (test - mean) @ beta


def replay(u, trust, held, train, pred, raw, ridge):
    bounded = np.clip(held / np.sqrt((train**2).mean(0)).clip(min=1e-9), -3, 3)
    probability = np.stack([trust, 1 - trust], -1)
    signs = u["link"][None, :, :, None] * probability[:, None, None]
    x = (bounded[None, :, None, None] * signs[..., None]).reshape(2, 48, 4, 64, 12)
    result = []
    for j in range(2):
        out = []
        for i in range(2):

            def dense(y, k="", i=i, j=j):
                return y @ u[f"ext{i}_{k}weight"][j].T + u[f"ext{i}_{k}bias"][j]

            value = dense(x[j]) if i == 0 else dense(np.tanh(dense(x[j], "0.")), "2.")
            out.append(value[..., 0])
        result.append(out)
    normalized = held / np.sqrt((train**2).mean(0)).clip(min=1e-9)
    direct = np.stack(
        [
            np.broadcast_to(val, (48, 2))
            for val in (
                raw[:, None],
                held[..., 0],
                held[..., 1],
                normalized[..., 0] + normalized[..., 1],
                ridge[:, None],
            )
        ]
    )
    manual = np.einsum("anc,snlhc->sanlh", direct, signs)
    np.testing.assert_allclose(manual, pred[:, 6:11], rtol=0, atol=2e-10)
    return np.abs(np.asarray(result) - pred[:, 11:]).max()


def success(choice, topic, cases, law, rates):
    chances = []
    for winner in (0, 1):
        high = topic[:, None] ^ cases[:, 1 - winner]
        hit = choice == high[..., None]
        chances.append((hit @ law[:, winner]).mean(-1))
    selected = sum(chances)
    high, low, _ = rates.T
    return 1 - high + selected[..., None] * (high - low)


def report():
    a = io.load(data.DEST, PINS[6347])
    p = io.load(policy.DEST, PINS[6352])
    s = io.load(score.DEST, PINS[6354])
    law = io.load(policy.previous.ex.dev.DEST, PINS[6311])["law"].mean(0)
    b = io.load(policy.previous.probe.policy.scope.previous.train.DEST, PINS[6274])
    errors = []
    for i, name in enumerate(policy.NAMES):
        v, u = policy.models(i, name)
        prior = io.load(data.dev.file(6294 + i, name), PINS[6294 + i])
        train, dx = features(a, prior, True)
        held, dy = features(a, v, False)
        for val, key in ((train, "devFeatures"), (held, "features")):
            np.testing.assert_allclose(val, u[key], rtol=0, atol=1e-10)
        ridge = primal(dx, dy, a["train"])
        np.testing.assert_allclose(ridge, u["ridge"], rtol=0, atol=1e-10)
        raw = margin(v["logits"][:96].astype(float).reshape(48, 2, 2))
        errors.append(
            replay(u, b["probability"][:, 0], held, train, p["scores"][i], raw, ridge)
        )
    if max(errors) > 2e-5:
        raise ValueError("External head replay")
    predicted = success(p["choice"], s["topic"], a["cases"], law, s["rates"])
    np.testing.assert_allclose(predicted, s["value"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        s["value"][..., 0::2], s["value"][..., 1::2], atol=1e-12, rtol=0
    )
    return {
        "run": 6355,
        "registration": data.REG,
        "sources": [
            PINS[k]
            for k in (6274, 6294, 6295, 6311, 6347, 6348, 6349, 6350, 6351, 6352, 6354)
        ],
        "layout": "External maximum error in predicted logits. Deviation from direct marginal calculation over all reports and settings.",
    }, {
        "deviation": abs(predicted - s["value"]).max((-1, -2)),
        "external": np.array(errors),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
