"""R5742. Verify gate training, writes, paired predictions and scored replays."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_gate_inputs as export
import rtm_carry_online_budget_confirmation_source_gate_live as model
import rtm_carry_online_budget_confirmation_source_gate_metrics as metrics

replay = metrics.replay
score = replay.score
DEST = score.path(5742, "gate_score")
CENTER = "46a0f2585e968183dd7cc04cdfad5e5c66224bc62094fdddf6aa1d63e128fdee"
MASK = "742675689eb3f8cd5e7333cf841a8bdb6c842cfadad279aeb550c7af3309065b"
LOCKS = (
    "2deb88f0e83cd1494eb03f9db3f7d0dcf31d68d76f30a05c0298e6b9e3a0f9d1",
    "3ef9f6b96414fef7cfcd7fa2f97d90875e976ac4b7603be9bfd902f46ef9d47a",
)
KEYS = (
    "run",
    "registration",
    "modelCode",
    "sources",
    "centered",
    "masked",
    "arms",
    "required",
    "names",
    "seeds",
    "flows",
    "fields",
    "fee",
    "margin",
)


def close(a, b, eps=1e-10):
    np.testing.assert_allclose(a, b, atol=eps, rtol=0)


def softmax(x):
    z = np.exp(x - x.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def adam(x, y, order):
    """NumPy replay of the torch gate optimization using the stored batches."""
    w = np.zeros(33)
    m, v = np.zeros_like(w), np.zeros_like(w)
    trace = []
    for step, index in enumerate(order, 1):
        inputs = np.column_stack((x[index], np.ones(len(index))))
        a = inputs @ w
        b = y[index]
        g = inputs.T @ ((0.5 + 0.5 * np.tanh(0.5 * a)) - b) / len(index)
        norm = np.linalg.norm(g)
        trace.append([np.mean(np.logaddexp(0.0, a) - a * b), norm])
        g *= min(1.0, 1.0 / (norm + 1e-6))
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= 0.02 * m / (1 - 0.9**step) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return w, np.array(trace)


def verify_training(f, trunk):
    np.testing.assert_array_equal(f["batch"], trunk["batch"])
    with np.load(score.train.RAW) as source:
        y = source["y"]
    prob = softmax(f["trainLogits"])
    assigned = (
        np.take_along_axis(prob, y[None, :, None, None, None], axis=-1)[..., 0] ** 4
    )
    target = (assigned @ np.array([0.0, 0.5, 1.0])) / assigned.sum(-1)
    close(f["target"], target)
    features, weight, history, order = (
        f[k] for k in ("trainInput", "weight", "history", "batch")
    )
    errors = []
    for i, j in np.ndindex(3, 7):
        w, h = adam(
            features[i, :, j], target[i, :, model.ENDS.index(model.PARAM[j])], order[i]
        )
        close(w, weight[i, j], 1e-8)
        close(h, history[i, j], 1e-8)
        errors.append(abs(w - weight[i, j]).max())
    return float(max(errors))


def encode(x, enc):
    a = np.concatenate([x, np.ones((len(x), 2, 1))], axis=-1)
    return 0.15 * np.tanh(np.einsum("nki,skij->nsjk", a, enc))


def direct(z):
    a, b = (z / 0.1).transpose(3, 0, 1, 2)
    return np.concatenate([a * b, (a + b) / np.sqrt(2)], -1)


def verify_reader(i, bundle):
    name = score.BONES[i]
    p = score.path(model.RUN[name], "gate-" + name)
    score.source.prev.verify(p, LOCKS[i])
    meta = json.loads(p.read_text())
    score.check_live(meta["live"], name)
    orig = score.path(5729 + i, "live-" + name)
    score.source.prev.verify(orig, score.TRAINED[i])
    if meta["live"]["revision"] != json.loads(orig.read_text())["live"]["revision"]:
        raise ValueError("Backbone changed")
    with (
        np.load(p.with_suffix(".npz")) as f,
        np.load(orig.with_suffix(".npz")) as trunk,
    ):
        for k, expected in {
            "run": model.RUN[name],
            "registration": model.REG,
            "arms": metrics.ARMS[:14],
            "seeds": score.live.SEEDS,
            "inputs": model.INPUT,
            "name": name,
            "training": score.live.LOCK,
            "weights": model.WEIGHTS[name],
        }.items():
            np.testing.assert_array_equal(f[k], expected)
            np.testing.assert_array_equal(meta[k], expected)
        error = verify_training(f, trunk)
        g, z, first, second, logits = (
            f[k] for k in ("g", "writes", "first", "second", "logits")
        )
        enc, w, bias, gate = (
            trunk["encoder"],
            trunk["weight"],
            trunk["bias"],
            f["weight"],
        )
        if not all(np.isfinite(a).all() for a in (g, z, first, second, logits, gate)):
            raise ArithmeticError("Invalid prediction")
        for arm in range(14):
            j = model.PARAM[arm] if arm < 7 else 0
            x = bundle[{12: "wrong", 13: "restored"}.get(arm, "x")]
            full = encode(x, enc[:, j])
            blank = encode(replay.policy.blank(x), enc[:, j])
            if arm < 7 or arm >= 12:
                features = first[:, :, arm if arm < 7 else arm - 5]
                close(features[..., :16], full.reshape(len(x), 3, 16) / 0.1)
                if arm in (3, 5):
                    close(features[..., 16:], direct(full))
                if arm in (4, 6):
                    close(features[..., 16:], 0)
                weights = gate[:, arm if arm < 7 else 0]
                s = np.einsum("nsi,si->ns", features, weights[:, :32]) + weights[:, 32]
                close(g[:, :, arm], 0.5 + 0.5 * np.tanh(0.5 * s))
            expected = blank + g[:, :, arm, None, None] * (full - blank)
            close(z[:, :, arm], expected)
            if arm in (6, 7):
                close(second[:, :, arm], 0)
            if arm == 5:
                close(second[:, :, arm], direct(expected))
            vec = np.concatenate(
                (expected.reshape(len(x), 3, 16) / 0.1, second[:, :, arm]), -1
            )
            pred = np.einsum("nsi,sij->nsj", vec, w[:, j]) + bias[:, j]
            close(logits[:, :, arm], pred, 1e-8)
        close(z[:, :, 0], z[:, :, 13], 1e-8)
        return (
            softmax(logits),
            g,
            {
                "trainingError": error,
                "restoredWrite": float(abs(z[:, :, 0] - z[:, :, 13]).max()),
                "meanGate": g[:, :, 0].mean(axis=0).tolist(),
                "wrongWriteChanged": int(
                    np.count_nonzero((z[:, :, 0] != z[:, :, 12]).any((2, 3)))
                ),
            },
        )


def report():
    score.source.prev.verify(score.train.DEST, score.fit.LOCK)
    score.source.prev.verify(replay.DEST, CENTER)
    score.source.prev.verify(replay.mask.DEST, MASK)
    bundle = export.pack()
    pred, gates, diagnostics = zip(
        *(verify_reader(i, bundle) for i in range(2)), strict=True
    )
    prob = np.stack(pred, axis=1)
    g = np.stack(gates, axis=1)
    doc = {
        "run": 5742,
        "registration": model.REG,
        "modelCode": "0190c86f2856aed1865358277a36cef076658dda",
        "sources": LOCKS,
        "centered": CENTER,
        "masked": MASK,
        "names": score.BONES,
        "seeds": model.live.SEEDS,
        "arms": metrics.ARMS,
        "required": metrics.REQUIRED,
        "fee": score.loss.FEE,
        "margin": score.MARGIN,
        "fields": score.loss.FIELDS,
        "flows": replay.FLOWS,
        "audit": diagnostics,
        "draws": 5000,
        "bootstrapSeed": 573200,
        "axes": {
            "values/adjustedValues": "row backbone seed method field",
            "means/adjustedMeans": "backbone seed method field",
            "g": "row backbone seed internal method",
            "interval": "backbone seed method minus hidden loss [bounds], hidden omitted",
            "selectMeans/Interval": "backbone seed high/low forced zero minus one loss [bounds]",
            "selectCounts": "backbone seed high/low",
            "selectArmMeans": "backbone seed high/low chosen/zero/one field",
        },
    }
    raw = {}
    with (
        np.load(replay.DEST.with_suffix(".npz")) as base,
        np.load(replay.mask.DEST.with_suffix(".npz")) as blank,
    ):
        prior = base["prior"]
        pos = 0
        for name, src in zip(
            replay.FLOWS, (replay.SOURCES[:2], replay.SOURCES[2:]), strict=True
        ):
            v = replay.load_flow(src)
            n = len(v["ids"])
            idx = slice(pos, pos + n)
            close(prob[idx, ..., 10, :], v["probs"][..., 0, :], 1e-8)
            if name == "service":
                close(prob[idx, ..., 8, :], blank["probs"][..., 0, :], 1e-8)
            doc[name], r = metrics.evaluate(v, prob[idx], g[idx], prior)
            close(r["baseline"], base[name + "_baseline"])
            close(r["adjusted"][..., 10, :], base[name + "_adjusted"][..., 0, :], 1e-8)
            raw.update({name + "_" + k: a for k, a in r.items()})
            pos += n
    if pos != len(g):
        raise ValueError("Extra predictions")
    doc["passAll"] = all(
        doc[n][k]
        for n in replay.FLOWS
        for k in ("passPractical", "passUnique", "passSelective")
    )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
