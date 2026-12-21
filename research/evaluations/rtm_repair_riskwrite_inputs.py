"""R6869. Construct training examples and blind feature vectors from purchased bits."""

import numpy as np
import rtm_repair_poolrisk_data as pool
import rtm_repair_poolrisk_policy as acquisition
import rtm_repair_riskwrite_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.INPUT
LOCK = "bd6ed98e55173e7495001dd3233b0220226d7abe6840055f6fb1cfc8a8c7f1b8"
COMMIT = "f337021a8d3c68cc8198f25c3f764a1a20ac291e"


def states(p, q, receipt):
    # Both axes are bought together. Combine the likelihoods on the original grid.
    pair = receipt[..., 0] >= 0
    if (
        not np.isin(receipt, [-1, 0, 1]).all()
        or not np.array_equal(pair, receipt[..., 1] >= 0)
        or not (pair.sum(-1) == 8).all()
    ):
        raise ValueError("Expected eight complete purchases")
    idx = np.where(pair, 2 * receipt[..., 0] + receipt[..., 1], 0)

    def likelihood(values):
        return np.take_along_axis(values[:, :, None], idx[..., None], axis=-1)[..., 0]

    prior = acquisition.GRID
    likelihoods = (
        likelihood(p)[..., None] * (1 - prior) + likelihood(q)[..., None] * prior
    )
    evidence = np.where(pair[..., None], np.log(likelihoods), 0.0).sum(-2)
    w = np.exp(evidence - evidence.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    r = w @ prior
    return np.stack([r, np.sqrt((w * (prior - r[..., None]) ** 2).sum(-1))], axis=-1)


def get(data, select, current, table):
    records = []
    # purchase() expects a strategy dimension, each slice is one independent audit.
    for i in range(current.shape[2]):
        records.append(
            acquisition.purchase(data, select[:, :, None], current[:, :, i], table)[
                :, :, 0
            ]
        )
    return np.stack(records, axis=2)


def evidence(a, priv, table):
    local = {"family": a["localFamily"], "start": a["localStart"]}
    observed = get(local, a["localSelect"], priv["localCurrent"], table)
    outer = get(a, a["select"], priv["current"][:, :, None], table)
    damaged = observed.copy()
    i, j, k = np.indices(damaged.shape[:3])
    t = (damaged[..., 0] >= 0).argmax(-1)
    damaged[i, j, k, t, 0] ^= 1
    clean = states(a["localP"], a["localQ"], observed)
    bad = states(a["localP"], a["localQ"], damaged)
    damaged[i, j, k, t, 0] = observed[i, j, k, t, 0]
    fixed = states(a["localP"], a["localQ"], damaged)
    np.testing.assert_array_equal(clean, fixed)
    ext = states(a["p"][:, :, :16], a["q"][:, :, :16], outer)
    return {
        "localReceipt": observed,
        "remoteReceipt": outer,
        "localState": clean,
        "remoteState": ext,
        "badState": bad,
        "recoveredState": fixed,
    }


def prompts():
    from rtm_repair_focus_tools import DESCRIPTIONS, FAMILIES

    questions = []
    for tool, axis, lang in np.ndindex(6, 2, 2):
        task = f"{FAMILIES[tool]} / {DESCRIPTIONS[tool][axis]}\n"
        if lang == 0:
            task += "Will this setting stay the same or change?\nA. Same\nB. Changed\nAnswer:"
        else:
            task += "이 설정이 이전과 같을까요, 달라질까요?\nA. 유지\nB. 변경\n답:"
        questions.append(task)
    return np.asarray(questions)


def channels(p, probe, belief):
    # Axes on p: panel, environment, task, transition. Probe prepends model.
    sign = 1.0 - 2 * pool.tools.bits(np.arange(4, dtype=np.uint8)).astype(float)
    mu = p @ sign
    x = np.where(probe, mu[None, ..., 0], mu[None, ..., 1])
    y = (p @ sign.prod(-1))[None, ..., None] * np.array([1.0, -1.0])
    return np.stack(
        np.broadcast_arrays(
            x[:, :, :, None, :, None],
            y[:, :, :, None, :, :],
            belief[None, ..., 0, None, None],
            belief[None, ..., 1, None, None],
        ),
        axis=-1,
    )


def route(data, priority):
    axis = (np.take(priority[:, 0], data["ticket"], axis=1) < 0.5 - 1e-12).astype(
        np.uint8
    )
    row = (
        4 * data["family"][None, :, :, 16:]
        + 2 * (1 - axis)
        + np.repeat([0, 1, 0, 1], 2)
    )
    return axis, row


def training(priority):
    a = io.load(pool.DEST, PINS[6862])
    design = io.load(pool.file(6863, "design"), PINS[6863])
    policy = io.load(pool.file(6864, "policy"), PINS[6864])
    _, priv = pool.generate()
    # Only the first distribution panel and shared-risk case enter training.
    h = states(
        design["p"][:1, :, :16], design["q"][:1, :, :16], policy["receipt"][:1, :, :1]
    )
    np.testing.assert_allclose(h[..., 0], policy["rho"][:1, :, :1], rtol=0, atol=1e-12)
    axis, row = route({k: v[:1] for k, v in a.items()}, priority)
    np.testing.assert_array_equal(axis[:, 0], policy["probe"][0].transpose(1, 0, 2))
    rng = np.random.default_rng(src.SEEDS[-1])
    outcome = (
        (rng.random((256, 8, 1)) >= priv["truth"][0].cumsum(-1)[..., :3])
        .sum(-1)
        .astype(np.uint8)
    )
    outcome ^= (rng.random((256, 8)) < priv["rho"][0, :, 0, None]) * rng.integers(
        1, 3, size=(256, 8), dtype=np.uint8
    )
    bits = pool.tools.bits(outcome)
    seen = np.where(axis[:, 0], bits[..., 1], bits[..., 0])
    target = 1 - np.where(axis[:, 0], bits[..., 0], bits[..., 1])
    values = channels(design["p"][:1, :, 16:], axis, h)[:, 0, :, 0]
    x = np.take_along_axis(values, seen[..., None, None], axis=-2)[..., 0, :]
    return {
        "train": x.reshape(2, 2048, 4),
        "trainRow": row.reshape(2, -1),
        "label": target.reshape(2, -1),
        "trainingBit": outcome,
    }


def report():
    if PINS[6868] != LOCK:
        raise ValueError("Unexpected design")
    a = io.load(src.DEST, LOCK)
    public, priv = src.generate()
    for k, v in public.items():
        np.testing.assert_array_equal(a[k], v)
    _, table = pool.tools.library()
    np.testing.assert_array_equal(table, io.load(pool.tools.DEST, PINS[6851])["table"])
    priority = io.load(pool.text.file(6847, "policy"), PINS[6847])["probability"]
    axis, row = route(a, priority)
    ev = evidence(a, priv, table)
    features = {
        k: channels(a["p"][:, :, 16:], axis, ev[state])
        for k, state in (
            ("test", "localState"),
            ("bad", "badState"),
            ("restored", "recoveredState"),
            ("external", "remoteState"),
        )
    }
    np.testing.assert_array_equal(features["test"], features["restored"])
    return {
        "run": 6869,
        "registration": REG,
        "sources": [PINS[n] for n in (6847, 6851, 6862, 6863, 6864, 6868)],
        "freeze": LOCK,
        "commit": COMMIT,
        "models": src.MODELS,
        "seeds": src.SEEDS,
        "layout": "Test vectors by model, panel, environment, transfer case, ticket, observed XOR and feature. Features are individual mean, signed relation, estimated risk, posterior SD. External has one case. No test mode or risk label. Training uses historical panel one with a fresh realized response.",
    }, {
        "prompt": prompts(),
        "probe": axis,
        "row": row,
        **ev,
        **training(priority),
        **features,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
