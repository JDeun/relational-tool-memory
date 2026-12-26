"""R6457. Query the sign-reversed pair only when both histories favor one action."""

import numpy as np
import rtm_repair_ordered_score as core

prior = core.policy
PINS = core.PINS
io = core.io
REG = "a54b9f964a6bc13febd5a04cf2c40dab28bb7680"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-odd-{label}.json"


DEST = file(6457, "policy")
EXTRA = (
    "agreeOnly",
    "conflictOnly",
    "always",
    "subtractBase",
    "directAgreement",
    "oddLinear",
    "oddTanh",
    "twoPure",
    "selectEpisode",
    "selectRelation",
)
HEADS = prior.HEADS + EXTRA
PRIMARY = 30
EXT = (*range(3, 26), 35, 36)
MATCH = (*range(26, 30), 38, 39)


def split(x):
    if x.shape[-1] % 4:
        raise ValueError("Incomplete sign orbit")
    other = x.reshape(*x.shape[:-1], -1, 4)[..., ::-1].reshape(x.shape)
    return 0.5 * (x - other), 0.5 * (x + other)


def reads(u, xy):
    agree = xy[:, 0] * xy[:, 1] < 0
    post = u["margin"][:, :, 0]
    odd, even = split(post)
    pure = u["pure"]
    pooled = pure.mean(-1)
    mixed = prior.read(np.stack([pooled, pure[..., 0], pure[..., 1]], axis=1), xy)[1]
    multiple = [
        np.where(agree, odd, post),
        np.where(agree, post, odd),
        odd,
        post - u["base"][None, :, None],
        np.where(agree, xy[:, 0], post),
    ]
    external = split(u["external"])[0]
    matched = np.concatenate(
        [mixed[:, :1], np.where(agree, mixed[:, :1], mixed[:, 1:])], axis=1
    )
    result = np.concatenate([np.stack(multiple, axis=1), external, matched], axis=1)
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite controls")
    return np.sign(result).astype(np.int8), odd, even


def report():
    u = io.load(prior.DEST, PINS[6451])
    z = io.load(core.sample.DEST, PINS[6448])
    v = io.load(core.sample.source.previous.score.channel.DEST, PINS[6412])
    ids = z["eval"]
    np.testing.assert_array_equal(v["reverse"][ids], ids[:, :, ::-1])
    xy = v["part"][ids.reshape(-1, 2)].sum(-1)
    flags = xy[:, 0] * xy[:, 1] < 0
    if not (flags.reshape(-1, 4).sum(1) == 2).all():
        raise ValueError("Unbalanced reversal")
    logs = []
    for j, name in enumerate(prior.MODELS):
        result = io.load(core.data.file(6449 + j, "apply-" + name), PINS[6449 + j])
        alt, odd, even = reads(result, xy)
        choice = np.concatenate([u["choice"][j], alt], 1)
        np.testing.assert_array_equal(
            choice[:, PRIMARY][..., ~flags], choice[:, 0][..., ~flags]
        )
        logs.append({"choice": choice, "odd": odd, "even": even})
    return {
        "run": 6457,
        "registration": REG,
        "sources": [PINS[n] for n in (6412, 6448, 6449, 6450, 6451)],
        "heads": HEADS,
        "layout": "First thirty signed decisions reproduced as-is. Odd and even logit-margin components from a simultaneous reversal of both histories. Agree denotes equal recommended actions, i.e. opposite raw history signs.",
    }, {"agree": flags, **{k: np.stack([r[k] for r in logs]) for k in logs[0]}}


if __name__ == "__main__":
    io.save(DEST, *report())
