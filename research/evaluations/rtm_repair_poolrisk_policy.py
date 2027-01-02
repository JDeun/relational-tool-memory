"""R6864. Infer a hidden risk from paid receipts and precommit both responses."""

import numpy as np
import rtm_repair_poolrisk_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6864, "policy")
LOCK = "39be28d292526a2e589a564afa4f61063db81d29dabf92474112621757c63b9e"
COMMIT = "fa1c4344eebfef58c84775d4b10aaabedbcec736"
GRID = (np.arange(33) + 0.5) / 33
TOL = 1e-12


def purchase(data, selected, settings, table):
    if selected.dtype != bool or not (selected.sum((-2, -1)) == 16).all():
        raise ValueError("Wrong audit budget")
    # Recover purchased transitions by comparing serialized probe responses.
    receipt = np.full(selected.shape, -1, np.int8)
    i, j, k, t, a = np.nonzero(selected)
    modes = src.tools.bits(settings)[i, j, t, a]
    family = data["family"][i, j, t]
    ids = np.unique(table, return_inverse=True)[1].reshape(table.shape)
    output = ids[family, a, 1, modes]
    prior = src.tools.bits(data["start"])[i, j, t, a]
    receipt[i, j, k, t, a] = (output == ids[family, a, 1, 1]) ^ prior
    return receipt


def posterior(p, q, receipt):
    if (
        p.shape != q.shape
        or p.shape[-2:] != (16, 4)
        or receipt.shape != (*p.shape[:-2], 3, 16, 2)
        or not np.isin(receipt, [-1, 0, 1]).all()
        or not ((receipt >= 0).sum((-1, -2)) == 16).all()
    ):
        raise ValueError("Invalid observation")
    states = src.tools.bits(np.arange(4, dtype=np.uint8))
    observed = receipt[..., None, :]
    match = ((observed < 0) | (observed == states)).all(-1)
    a = (match * p[..., None, :, :]).sum(-1)
    b = (match * q[..., None, :, :]).sum(-1)
    if not (np.isfinite(a + b) & (a > 0) & (b > 0)).all():
        raise ValueError("Degenerate likelihood")
    evidence = np.log((1 - GRID) * a[..., None] + GRID * b[..., None]).sum(-2)
    weights = np.exp(evidence - evidence.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    return weights @ GRID, weights


def forecast(p, rho, probe):
    if (
        p.shape[-2:] != (8, 4)
        or rho.shape != (*p.shape[:-2], 3)
        or probe.shape != (*p.shape[:-2], 2, 8)
        or not np.isin(probe, [0, 1]).all()
        or not (np.isfinite(rho) & (rho >= 0) & (rho <= 1)).all()
    ):
        raise ValueError("Invalid target")
    signs = 1 - 2 * src.tools.bits(np.arange(4, dtype=np.uint8)).astype(float)
    mean = p @ signs
    unobserved = np.where(probe, mean[..., None, :, 0], mean[..., None, :, 1])
    interaction = (p @ signs.prod(-1))[..., None, :] * np.ones_like(probe, float)
    fixed = np.broadcast_to(np.arange(5) / 4, (*rho.shape[:-1], 5))
    risk = np.concatenate((rho, fixed), -1)[..., None, :, None, None]
    single = (1 - risk) * unobserved[..., None, :, None]
    relation = (1 - 2 * risk) * interaction[..., None, :, None] * np.array([1.0, -1.0])
    # Dividing by two gives joint mass of no flip minus joint mass of flip.
    return ((single + relation) < -2 * TOL).astype(np.uint8)


def predict(data, design, receipt, priority):
    p, q = design["p"], design["q"]
    r, w = posterior(p[..., :16, :], q[..., :16, :], receipt)
    probe = (
        np.take(priority[:, 0], data["ticket"], axis=1).transpose(1, 2, 0, 3)
        < 0.5 - TOL
    ).astype(np.uint8)
    answers = forecast(p[..., 16:, :], r, probe)
    return {
        "receipt": receipt,
        "probe": probe,
        "rho": r,
        "posterior": w,
        "answers": answers,
    }


def report():
    if PINS[6863] != LOCK:
        raise ValueError("Unexpected acquisition")
    design = io.load(src.file(6863, "design"), LOCK)
    a = io.load(src.DEST, PINS[6862])
    prior = io.load(src.text.file(6847, "policy"), PINS[6847])["probability"]
    public, private = src.generate()
    for k, v in public.items():
        np.testing.assert_array_equal(a[k], v)
    _, table = src.tools.library()
    np.testing.assert_array_equal(table, io.load(src.tools.DEST, PINS[6851])["table"])
    rec = purchase(a, design["select"], private["current"], table)
    out = predict(a, design, rec, prior)
    rows = rec.copy()
    i, j = np.indices(rows.shape[:2])
    t = (rows[:, :, 0, :, 0] >= 0).argmax(-1)
    rows[i, j, 0, t, 0] ^= 1
    wrong = predict(a, design, rows.copy(), prior)
    rows[i, j, 0, t, 0] = rec[i, j, 0, t, 0]
    replay = predict(a, design, rows, prior)
    for k, v in out.items():
        np.testing.assert_array_equal(v, replay[k])
    out.update(
        wrongRho=wrong["rho"][..., 0],
        wrongAnswers=wrong["answers"][:, :, :, 0],
        errorRow=t,
        restored=np.asarray(True),
    )
    return {
        "run": 6864,
        "registration": REG,
        "sources": [PINS[n] for n in (6847, 6851, 6862, 6863)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": src.METHODS,
        "models": src.MODELS,
        "layout": "Receipts by panel, batch, method, support and axis with missing -1. Posterior and mean per acquisition. Held-out probe axis by panel, batch, model and ticket. Answers insert method before ticket and append the two possible probe responses. Wrong arrays after a single bad receipt per batch.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
