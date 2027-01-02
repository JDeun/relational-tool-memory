"""R6313. Audit the independent receipts, weights, gates and counterfactual histories."""

import json

import numpy as np
import rtm_repair_offset_audit as audit
import rtm_repair_offset_reference as check
from rtm_repair_stream_verify import close

score = audit.score
policy = score.policy
io = score.io
data = score.data
PINS = data.PINS
equal = np.testing.assert_array_equal


def features(v, a, dev):
    fam = a["dev_family" if dev else "family"]

    def now(k):
        raw = (
            v[k][:384].reshape(96, 2, 2, -1)[:, 0]
            if dev
            else v[k][:96].reshape(48, 2, -1)
        )
        return raw

    def past(k):
        z = v[k][384:480] if dev else v[k][96:144]
        return z.reshape(-1, 2, 2, 2, z.shape[-1])[fam]

    h = a["dev_history" if dev else "history"]
    return check.features(
        now("mlpInput"), past("mlpInput"), now("logits"), past("logits")
    ), check.linkage(h, a["cases"])[fam]


def controls(i, name, a, b, p):
    v, u = policy.models(i, name)
    prev = io.load(data.scope.file(6294 + i, name), PINS[6294 + i])
    h = json.loads(data.file(6305 + i, name).read_text())
    other = json.loads(data.scope.file(6294 + i, name).read_text())
    equal(h["revision"], other["revision"])
    equal(h["question"]["tokenIds"], other["question"]["tokenIds"])
    train, link = features(prev, a, True)
    held, sign = features(v, a, False)
    close(train, u["devFeatures"])
    equal(link, u["devLink"])
    close(held, u["features"])
    equal(sign, u["link"])
    scale = np.sqrt((train**2).mean(0)).clip(1e-9)
    close(scale, u["scale"])
    dim = v["mlpInput"].shape[-1]
    for j, seed in enumerate(policy.run.SEEDS):
        idx, c, hist, target = u["trainIndex"][j].T
        rng = np.random.default_rng(seed)
        equal(idx, rng.integers(96, size=4096))
        equal(c, rng.integers(4, size=4096))
        equal(a["observed"][:, :6], b["test"][hist])
        equal(target, a["train"][idx] ^ a["cases"][c, 1 - a["observed"][:, 6]])
        alpha = b["probability"][j, 0]
        w = np.stack([alpha, 1 - alpha], -1)
        z = (
            np.clip(held / scale, -3, 3)[:, None, None]
            * sign[:, :, None, :, None]
            * w[:, :, None]
        )
        x = z.reshape(48, 4, 64, 12).astype(np.float32).astype(float)

        def param(key, j=j):
            return u[key][j].astype(float)

        close(
            (x @ param("ext0_weight").T + param("ext0_bias"))[..., 0],
            u["external"][j, 0],
            2e-5,
        )
        width = len(param("ext1_0.bias"))
        if not 14 * width + 1 <= 12 * dim < 14 * (width + 1) + 1:
            raise ValueError("Parameter accounting")
        hidden = np.tanh(x @ param("ext1_0.weight").T + param("ext1_0.bias"))
        close(
            (hidden @ param("ext1_2.weight").T + param("ext1_2.bias"))[..., 0],
            u["external"][j, 1],
            2e-5,
        )
        d = x[:, :, (3, 60)[j]] @ param("matrix")
        close(
            d / np.linalg.norm(d, axis=-1, keepdims=True).clip(1),
            u["snapshot"][j],
            1e-6,
        )
        for arm, s in enumerate((0, 1, 0.5), 5):
            direct = ((held[:, :, 0] - s * held[:, :, 1])[:, None] * sign) @ w.T
            close(direct, p["scores"][i, j, arm])
        close(
            p["scores"][i, j, :4],
            policy.margin(u["logits"][j]) - held[:, 0, 0, None, None],
        )
        off = u["ordinary_logits"][j]
        close(off[0], off[1], 0.001)
        equal(off[0].argmax(-1), off[1].argmax(-1))


def verify(a, p, q, y, r):
    b = io.load(policy.scope.previous.train.DEST, PINS[6274])
    for i, name in enumerate(policy.NAMES):
        controls(i, name, a, b, p)
    equal(p["scores"] < 0, p["choice"])
    cases = a["cases"]
    for j in (0, 1):
        predicted = np.where(
            (p["choice"] == j)[..., None, None], cases[:, j], cases[:, j, None]
        )
        equal(predicted, q["prediction"][..., j])
    for f, j, k in np.ndindex(6, 2, 4):
        equal(q["receipts"][f, j, k], q["book"][f, j, cases[k, j]])
    law = audit.ref.mass(b["test"])
    close(law, y["law"])
    expected = audit.ref.expected(y["topic"], cases, p["choice"], law)
    close(expected, y["success"])
    close(expected[:, :, 0].mean((2, 3)), r["recovery"][0])
    close(r["recovery"][0], r["recovery"][2])
    equal(y["topic"][y["pairs"]], np.tile([0, 1], (24, 1)))
    equal(np.sort(y["pairs"].ravel()), np.arange(48))
    equal(a["family"][y["pairs"]], np.repeat(np.arange(6), 8).reshape(24, 2))
    for m, s in np.ndindex(2, 2):
        values = expected[m, s].mean(axis=(-1, -2))
        whole = values.mean(-1)
        local = values[:, y["pairs"].ravel()].reshape(len(whole), 6, 8).mean(2)
        close(whole, y["pooled"][m, s])
        close(local, y["tools"][m, s])
        score0 = p["scores"][m, s, :, :, 0]
        weighted = np.einsum("anh,ehw->an", score0, law) / 3
        close(weighted, y["semantic"][m, s])
        correct = (weighted < 0) == y["topic"]
        hits = correct.sum(-1)
        both = np.array(
            [sum(bool(row[i] and row[j]) for i, j in y["pairs"]) for row in correct]
        )
        equal(hits, y["hits"][m, s])
        equal(both, y["both"][m, s])
        gains = whole[0] - whole
        risk = (local - local[0]).max(-1)
        checks = [
            hits[0] >= hits[1] + 2,
            both[0] >= both[1] + 2,
            gains[1] >= 0.01 - 1e-12,
            risk[1] <= 0.03 + 1e-12,
            min(gains[2:4]) >= -1e-12,
            gains[4] >= 0.03 - 1e-12,
            min(gains[5:]) >= 0.01 - 1e-12,
            max(risk[5:]) <= 0.02 + 1e-12,
        ]
        equal(checks, y["checks"][m, s])
        equal(all(checks[:5]), y["passed"][m, s])
        equal(all(checks), y["distinct"][m, s])


def main():
    saved = []
    for n, m in (
        (6304, data),
        (6309, policy),
        (6310, score.probe),
        (6311, score),
        (6312, audit),
    ):
        x = io.load(m.DEST, PINS[n])
        replay = m.report()[1]
        if replay.keys() != x.keys():
            raise ValueError("Missing data")
        for k, v in x.items():
            if v.dtype.kind == "f":
                close(replay[k], v)
            else:
                equal(replay[k], v)
        saved.append(x)
    verify(*saved)
    print(
        "Checked actions",
        saved[1]["choice"].size,
        "passed",
        saved[-2]["passed"].sum(),
        "unique",
        saved[-2]["distinct"].sum(),
    )


if __name__ == "__main__":
    main()
