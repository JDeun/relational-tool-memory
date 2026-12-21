"""R6418. Freeze all decisions before reading the held pair key."""

import json

import numpy as np
import rtm_repair_reweight_channel as channel
import rtm_repair_reweight_run as run
import torch
from torch import nn

data = channel.data
io = data.io
PINS = data.PINS
DEST = data.file(6418, "policy")
prior = channel.score.policy
MODELS = prior.MODELS
HEADS = (
    "post",
    "off",
    "raw",
    "subtract",
    "contrast",
    "sum",
    "ridge",
    "linear",
    "tanh",
    "pureEpisode",
    "pureRelation",
    "odd",
    "oddEpisode",
    "oddRelation",
)
EXT = slice(2, 9)
MATCH = slice(9, 11)
ODD = 11
TWO = slice(12, 14)


@torch.no_grad()
def external(u, m, x):
    width = u["ext1_0.bias"].shape[-1]
    scores = []
    for j in range(2):
        models = [
            nn.Linear(13, 1),
            nn.Sequential(nn.Linear(13, width), nn.Tanh(), nn.Linear(width, 1)),
        ]
        for i, head in enumerate(models):
            head.load_state_dict(
                {k: torch.from_numpy(u[f"ext{i}_{k}"][j]) for k in head.state_dict()}
            )
        vals = []
        for batch in torch.split(x, 4096):
            vals.append(torch.stack([head(batch).flatten() for head in models]))
        scores.append(torch.cat(vals, 1).reshape(2, 48, m))
    return torch.stack(scores).numpy()


def decisions(a, z, u, t, v):
    parts = v["part"]
    post = z["margin"]
    odd = post - post[..., v["reverse"]]
    np.testing.assert_array_equal(odd, -odd[..., v["reverse"]])
    base = z["base"]
    raw = np.broadcast_to(base[None, :, None], post.shape)
    feat = z["features"]
    err, coef, ridge = prior.separate.ridge(a, t, z)
    scaled = feat / u["scale"]
    text = np.stack(
        [
            base,
            feat[..., 0].mean(1),
            feat[..., 1].mean(1),
            scaled[..., :2].sum(-1).mean(1),
            ridge,
        ]
    )
    direction = parts.sum(-1)
    direction[np.abs(direction) < 1e-14] = 0
    direct = text[..., None] * direction
    x = run.trained.extended(
        torch.from_numpy(scaled.clip(-3, 3))[:, None],
        torch.from_numpy(parts),
        torch.from_numpy(base)[:, None],
    )
    other = external(u, len(parts), x.reshape(-1, 13))

    def matched(y):
        return np.take(y, v["pure"], axis=-1).swapaxes(-1, -2)[..., None] * direction

    scores = np.concatenate(
        [
            np.stack([post, raw], 1),
            np.stack([direct, direct]),
            other,
            matched(post),
            odd[:, None],
            matched(odd),
        ],
        1,
    )
    if scores.shape != (2, len(HEADS), 48, len(parts)) or not np.isfinite(scores).all():
        raise ValueError("Invalid decisions")
    return {
        "choice": np.sign(scores).astype(np.int8),
        "text": text,
        "pure": post[..., v["pure"]],
        "pureOdd": odd[..., v["pure"]],
        "ridgeError": err,
        "coef": coef,
        "external": other,
    }


def report():
    torch.set_num_threads(4)
    a = io.load(data.base.DEST, PINS[6394])
    v = io.load(channel.DEST, PINS[6412])
    rows = []
    for i, name in enumerate(MODELS):
        path = data.file(6416 + i, "apply-" + name)
        z = io.load(path, PINS[6416 + i])
        meta = json.loads(path.read_text())
        u = io.load(data.base.file(6398 + i, "apply-" + name), PINS[6398 + i])
        t = io.load(
            prior.separate.policy.prior.file(6369 + i, "apply-" + name), PINS[6369 + i]
        )
        if (
            tuple(s["seed"] for s in meta["details"]) != run.trained.SEEDS
            or np.min(z["repair"]) <= 0
        ):
            raise ValueError("Seeds or restoration")
        for s in meta["details"]:
            if (
                s["gap"] > 0.001
                or s["ratio"] > 0.10001
                or s["live"][0] != 24
                or s["live"][1] > 0.001
            ):
                raise ValueError("Unconfirmed replay")
        if (
            z["ordinary_flipCount"][:, 1].any()
            or z["ordinary_maxLogit"][:, 1].max() > 0.001
        ):
            raise ValueError("Inactive control")
        rows.append(decisions(a, z, u, t, v))
    return {
        "run": 6418,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6369, 6370, 6394, 6398, 6399, 6412, 6416, 6417)],
        "models": MODELS,
        "heads": HEADS,
        "layout": "Sign by model, seed, readout, new ticket and reachable write, including reversed channels. Positive checks operation zero. Odd contrasts two post margins. Pure controls use one or two final-layer reads before multiplication by the current direction.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
