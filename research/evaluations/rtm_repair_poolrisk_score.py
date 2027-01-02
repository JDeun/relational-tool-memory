"""R6866. Integrate every possible probe and target under three hidden transfer laws."""

import numpy as np
import rtm_repair_poolrisk_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6866, "score")
LOCK = "2a35511d2c5a31f81bc18133b8e5ed9bd695e3d52d8a1bc6e2993dab3624eeb4"
COMMIT = "5ff83504fe8bd6fcfdf1323f6cd5abe76c4535d0"


def measure(a, probe, answers, law, risk, table):
    if (
        law.shape != (*probe.shape[:2], 8, 4)
        or risk.shape != (*probe.shape[:2], 3)
        or probe.shape[2:] != (2, 8)
        or answers.shape[:3] != probe.shape[:3]
        or answers.shape[-2:] != (8, 2)
        or not np.isin(answers, [0, 1]).all()
        or not np.isin(probe, [0, 1]).all()
        or not np.isfinite(law).all()
        or law.min() < 0
        or not (np.isfinite(risk) & (risk >= 0) & (risk <= 1)).all()
        or not (table[..., 0] != table[..., 1]).all()
    ):
        raise ValueError("Bad replay inputs")
    np.testing.assert_allclose(law.sum(-1), 1, rtol=0, atol=1e-12)
    family = a["family"][:, :, None, 16:]
    start = src.tools.bits(a["start"][:, :, 16:])[:, :, None]
    ids = np.unique(table, return_inverse=True)[1].reshape(table.shape)

    def pick(x, k):
        return np.take_along_axis(x, k[..., None], axis=-1)[..., 0]

    # The support and target settings are disjoint. Decode only the purchased axis.
    hit = []
    for code in range(4):
        now = start ^ src.tools.bits(np.asarray(code, dtype=np.uint8))
        receipt = ids[family, probe, 1, pick(now, probe)]
        bit = (receipt == ids[family, probe, 1, 1]) ^ pick(start, probe)
        predicted = (
            np.where(bit[..., None, :], answers[..., 1], answers[..., 0])
            ^ pick(start, 1 - probe)[..., None, :]
        )
        actual = ids[family, 1 - probe, 2, pick(now, 1 - probe)]
        output = ids[family[..., None, :], (1 - probe)[..., None, :], 2, predicted]
        hit.append(output == actual[..., None, :])
    hit = np.stack(hit, -1)
    mass = law[:, :, None, None]
    stable = (hit * mass).sum(-1)
    reversal = (
        (hit[..., [1, 0, 3, 2]].astype(float) + hit[..., [2, 3, 0, 1]]) * mass
    ).sum(-1) / 2
    r = risk[..., None, None, None]
    value = stable[:, :, None] * (1 - r) + reversal[:, :, None] * r
    # Cross-check with a signed conditional expectation independent of response IDs.
    sign = 1.0 - 2 * src.tools.bits(np.arange(4, dtype=np.uint8))
    moment = pick((law @ sign)[:, :, None], 1 - probe)
    k = law @ sign.prod(-1)
    u = 1.0 - answers[..., 0] - answers[..., 1]
    v = answers[..., 1].astype(float) - answers[..., 0]
    x = (1 - r) * moment[:, :, None, :, None, :]
    y = (1 - 2 * r) * k[:, :, None, None, None, :]
    replay = 0.5 + 0.5 * (u[:, :, None] * x + v[:, :, None] * y)
    np.testing.assert_allclose(value, replay, rtol=0, atol=1e-12)
    return value, abs(value - replay).max()


def report():
    if PINS[6864] != LOCK:
        raise ValueError("Wrong lock")
    policy = io.load(src.file(6864, "policy"), LOCK)
    if (
        not policy["restored"]
        or not io.load(src.file(6865, "verify"), PINS[6865])["passed"]
    ):
        raise ValueError("Unverified policy")
    a = io.load(src.DEST, PINS[6862])
    public, private = src.generate()
    for key, y in public.items():
        np.testing.assert_array_equal(a[key], y)
    _, table = src.tools.library()
    np.testing.assert_array_equal(table, io.load(src.tools.DEST, PINS[6851])["table"])
    pred = np.concatenate(
        [policy["answers"], policy["wrongAnswers"][..., None, :, :]], axis=3
    )
    rate, err = measure(
        a, policy["probe"], pred, private["truth"], private["rho"], table
    )
    return {
        "run": 6866,
        "registration": REG,
        "sources": [PINS[n] for n in (6851, 6862, 6864, 6865)],
        "freeze": LOCK,
        "commit": COMMIT,
        "models": src.MODELS,
        "methods": src.METHODS,
        "cases": src.CASES,
        "layout": "Unobserved return-value accuracy by panel, batch, transfer, model, strategy, ticket. Wrong score removes strategy axis. Truth holds historical population laws. Risk holds evaluation probabilities.",
    }, {
        "truth": private["truth"],
        "risk": private["rho"],
        "rate": rate[..., :8, :],
        "wrong": rate[..., 8, :],
        "maxError": np.asarray(err),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
