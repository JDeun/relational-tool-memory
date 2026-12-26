"""R7743. Refit fixed-size predictors on two old panels before transfer."""

import numpy as np
import rtm_repair_memocontext_data as src
from rtm_repair_memodisplay_score import target
from rtm_repair_memokernel_policy import fit

REG = "0ad465345f135868ea1a00c178a44b21385f30ab"
io, PINS = src.io, src.PINS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memorefitted-{label}.json"


DEST = file(7743, "policy")


def evidence(d, r):
    phi = d["testPhi"].astype(np.float64)
    if phi.shape != (64, 2, 2, 2, phi.shape[-1]) or not np.isfinite(phi).all():
        raise ValueError("Incomplete features")
    a, b = int(d["baseWidth"]), d["oldPhi"].shape[-1]
    if not 0 < a < b < phi.shape[-1]:
        raise ValueError("Bad feature partition")
    product = phi[:, :, 0] * (phi[:, :, 1, 0] - phi[:, :, 1, 1])[:, :, None]
    e = np.add.reduceat(product, [0, a, b], axis=-1)
    row, _, l, rflip, _ = src.ROWS.T
    plain = np.stack(
        [
            np.stack(
                [
                    e[row, 0, w] * (1 - 2 * l[:, None]),
                    e[row, 1, v] * (1 - 2 * rflip[:, None]),
                ],
                1,
            )
            for w, v in src.WORLDS
        ]
    )
    if len(r) != 2:
        raise ValueError("Missing reader")
    parts = [plain]
    for item in r:
        signal = item["signals"].astype(float)
        if signal.shape != (4, 1024, 2, 6) or not np.isfinite(signal).all():
            raise ValueError("Bad signal")
        np.testing.assert_allclose(signal[..., :3], plain, atol=3e-5, rtol=0)
        parts.append(signal[..., 3:])
    return np.stack(parts)


def design(e):
    if e.shape != (4, 1024, 2, 3) or not np.isfinite(e).all():
        raise ValueError("Invalid predictors")
    x = 0.5 * np.tanh(16 * e)
    sign = 1 - 2 * src.ROWS[:, 4]
    return x, (np.einsum("wil,wir,i->wilr", x[:, :, 0], x[:, :, 1], sign)).reshape(
        -1, 9
    )


def predict(a, b, x):
    train = [design(z) for z in (a, b)]
    labels = 1 - 2 * (src.WORLDS[:, None, :] ^ src.ROWS[None, :, 2:4])
    side = fit(
        np.vstack([t.reshape(-1, 3) for t, _ in train]), np.tile(labels.ravel(), 2)
    )
    joint = fit(
        np.vstack([matrix for _, matrix in train]), np.tile(target().ravel(), 2)
    )
    t, matrix = design(x)
    sign = 1 - 2 * src.ROWS[:, 4]
    return (
        joint.reshape(3, 3),
        side,
        np.stack(
            [
                (matrix @ joint).reshape(4, 1024),
                (t @ side).prod(-1) * sign,
                x.sum(-1).prod(-1) * sign,
            ],
            -1,
        ),
    )


def policy(first, second, test):
    results = [predict(*e) for e in zip(first, second, test, strict=True)]
    joint, side, margins = [np.stack(z) for z in zip(*results, strict=True)]
    if margins.shape != (3, 4, 1024, 3) or not np.isfinite(margins).all():
        raise ValueError("Missing predictions")
    return {
        "joint": joint,
        "side": side,
        "margins": margins,
        "vote": np.where(abs(margins) <= 1e-12, 0, np.sign(margins)).astype(np.int8),
    }


def report():
    blocks = []
    pins = []
    for panel, n in ((src.previous.previous, 7704), (src.previous, 7719), (src, 7737)):
        data = io.load(panel.DEST, PINS[n])
        raw = [
            io.load(panel.file(j, m), PINS[j]) for j, m in enumerate(src.MODELS, n + 1)
        ]
        blocks.append(evidence(data, raw))
        pins.extend(PINS[i] for i in range(n, n + 3))
    return {
        "run": 7743,
        "registration": REG,
        "sources": pins,
        "layout": "Unweighted, Qwen and Gemma evidence by world, display and method (joint fit, shared side fit, sum product). Only the first two panels train either predictor.",
    }, policy(*blocks)


if __name__ == "__main__":
    io.save(DEST, *report())
