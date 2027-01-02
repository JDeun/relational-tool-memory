"""R6878. Verify all compressed answers against the full head and live-model archive."""

import numpy as np
import rtm_repair_gramread_cache as src
import rtm_repair_riskwrite_data as prev
from rtm_repair_riskwrite_replay import logits
from rtm_repair_riskwrite_verify import _scaled

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6878, "verify")
LOCK = "a68c4b834ca1979d5030dd10ad2ec64ce9a8f5f30721dde08f4311f4164fb2de"
COMMIT = "523a90e4e55c1416a387a724a6b800ecafc4aa84"


def direct(packet, row, features, theta):
    """Take dense matrix products through both original readouts, in bounded chunks."""
    k = packet["head"].astype(float) * packet["gain"].astype(float)
    k[1] *= -1
    directions = k / np.linalg.norm(k, axis=1, keepdims=True)
    ids = np.broadcast_to(row[:, :, None, :, None], features.shape[:-1]).reshape(-1)
    data = features.reshape(-1, 4)
    output = []
    for i in range(0, len(ids), 256):
        sl = slice(i, i + 256)
        h = packet["hidden"][ids[sl]].astype(float)
        values = _scaled(data[sl], theta.astype(float))
        w = (values @ directions) * (0.05 * np.linalg.norm(h, axis=-1, keepdims=True))
        diff = logits(packet, h + w) - logits(packet, h - w)
        output.append((diff[:, 0] - diff[:, 1]) / 2)
    return np.concatenate(output).reshape(features.shape[:-1])


def decide(values):
    return (values.mean(1) < -1e-12).astype(np.uint8).transpose(1, 2, 3, 0, 4, 5)


def expected(a, probe, score):
    law, risk = score["law"], score["risk"]
    signs = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    mu = law @ signs
    moment = law @ signs.prod(-1)
    known = np.where(
        probe.transpose(1, 2, 0, 3), mu[:, :, None, :, 0], mu[:, :, None, :, 1]
    )
    ignored = (1 - risk[..., None, None]) * known[:, :, None]
    product = (1 - 2 * risk[..., None, None]) * moment[:, :, None, None]
    return 0.5 + 0.5 * (
        (1.0 - a[..., 0] - a[..., 1]) * ignored
        + (a[..., 1].astype(float) - a[..., 0]) * product
    )


def report():
    if PINS[6877] != LOCK:
        raise ValueError("Changed reduction")
    reduced = io.load(src.file(6877, "policy"), LOCK)
    data = io.load(prev.INPUT, PINS[6869])
    frozen = io.load(prev.file(6872, "policy"), PINS[6872])
    target = io.load(prev.file(6873, "score"), PINS[6873])
    dense, live = [], []
    for j, m in enumerate(src.MODELS):
        p = io.load(prev.file(6870 + j, m), PINS[6870 + j])
        dense.append(
            [direct(p, data["row"][j], data["test"][j], t) for t in p["internal"]]
        )
        live.append(p["scores"][..., 0].astype(float))
    dense, live = np.asarray(dense), np.asarray(live)
    z = reduced["score"]
    if (
        dense.shape != z.shape
        or z.shape != (2, 2, 2, 128, 3, 8, 2)
        or not np.isfinite(z).all()
    ):
        raise ValueError("Unexpected score panel")
    ref = decide(live)
    np.testing.assert_array_equal(decide(z), reduced["answers"])
    np.testing.assert_array_equal(ref, frozen["answers"][:, :, :, :, 0])
    before = expected(ref, data["probe"], target)
    np.testing.assert_allclose(
        before, target["rate"][:, :, :, :, 0], rtol=0, atol=1e-12
    )
    now = expected(reduced["answers"], data["probe"], target)
    dense_error = abs(z - dense).reshape(2, 2, -1).max(-1)
    live_error = abs(z - live).reshape(2, 2, -1).max(-1)

    def count(a):
        return (a != reduced["answers"]).sum((1, 2, 4, 5))

    disagree = count(decide(dense))
    return {
        "run": 6878,
        "registration": REG,
        "sources": [PINS[n] for n in (6869, 6870, 6871, 6872, 6873, 6876, 6877)],
        "freeze": LOCK,
        "commit": COMMIT,
        "models": src.MODELS,
        "layout": "Max absolute score differences by model and seed. Decision differences by panel and model. Rates from exact target laws. Original scores were obtained with frozen model components in float32. Dense replay uses float64.",
    }, {
        "denseScore": dense,
        "denseError": dense_error,
        "liveError": live_error,
        "denseDisagree": disagree,
        "liveDisagree": count(ref),
        "rate": now.mean((1, 2, 4)),
        "gap": (now - before).mean((1, 2, 4)),
        "checked": np.asarray(z.size),
        "passed": np.asarray((dense_error <= 1e-10).all() and not disagree.any()),
        "livePass": np.asarray((live_error <= 0.002).all()),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
