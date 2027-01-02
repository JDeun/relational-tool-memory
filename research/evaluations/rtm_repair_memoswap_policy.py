"""R7472. Apply the frozen source reader with and without explicit binding."""

import numpy as np
import rtm_repair_memoswap_data as src
from rtm_repair_memoroute_policy import EPS, choose

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7472, "policy")
SHAPE = (8, 4, 2, 2, 2)
METHODS = ("latent", "characters", "bound latent", "bound query", "known source")


def binding(d):
    # Read function names from public headers, never from the desired instruction.
    out = np.empty((2, *SHAPE), bool)
    for i, j, l, s, r in np.ndindex(SHAPE):
        a, b, _ = src.headers(d["runs"][i, 2], l, s, 0)
        prefix = ("Function call ", "함수 호출 ")[l]
        for k, t in enumerate((a, b)):
            letter = t.removeprefix(prefix)[0]
            if not t.startswith(prefix) or letter not in ("F", "S"):
                raise ValueError("Unrecognized function tag")
            out[k, i, j, l, s, r] = letter == "S"
    return out


def match(old, r):
    # 2048 train rows precede the held-out rows.
    ix = np.arange(2048).reshape(32, -1)[src.ITEMS].flatten() + 2048
    if not np.array_equal(old["tokens"][ix], r["tokens"][:512]) or not np.array_equal(
        r["tokens"][:512], r["tokens"][512:1024]
    ):
        raise ValueError("Mismatched display lengths")
    if not np.isfinite(r["replayError"]).all() or r["replayError"].max() > 0.003:
        raise ValueError("Replay failed")
    for j, k in enumerate(ix):
        n = int(r["tokens"][j])
        a, b = r["neutral"][j, :n], r["neutral"][j + 512, :n]
        if (
            not np.array_equal(old["neutral"][k, :n], a)
            or not np.array_equal(np.sort(a), np.sort(b))
            or np.count_nonzero(a != b) != 2
        ):
            raise ValueError("Unexpected header difference")


def gap(x):
    x = x.astype(float)
    diff = x[..., 0] - x[..., 1]
    return diff[..., 0] - diff[..., 1]


def gates(d, z, raw):
    swapped = binding(d)
    hidden = []
    ask = []
    for i, (name, r) in enumerate(zip(src.MODELS, raw, strict=True)):
        x = r["h"].astype(float).reshape(256, 2, -1).mean(1)
        length = np.linalg.norm(x, axis=1, keepdims=True)
        if (
            (length <= 0).any()
            or not np.isfinite(length).all()
            or not np.isfinite(r["ask"]).all()
        ):
            raise ValueError("Invalid hidden or probe")
        value = ((x / length) @ z[name + "Weight"]).reshape(SHAPE)
        hidden.append(np.stack([z["hidden"][i, src.ITEMS], value]))
        ask.append(gap(r["ask"]))
    scores = np.stack(hidden)
    use = scores > EPS
    lexical = np.broadcast_to(z["char"][:, :, None, :] > EPS, use.shape)
    query = np.stack(ask)
    result = np.stack(
        [
            use,
            lexical,
            use ^ swapped,
            (query[:, None, None, :, :, None, :] > 1e-12) ^ swapped,
        ],
        -1,
    )
    return {"gates": result, "hidden": scores, "query": query, "swapped": swapped}


def choices(logits, fixed, routes):
    # Each source decision controls both worlds; display-order bias cancels first.
    vote = choose(gap(logits.reshape(3, *SHAPE, 2, 2)))
    memory = np.moveaxis(vote[1:], 0, -1)[..., None]
    off = vote[0, ..., None, None]
    direct = choose(fixed[:, None, None, None, None, :, None])
    copy = np.array([1, -1], np.int8)[:, None, None, None]
    active = routes[..., None, :]
    return np.stack(
        [
            np.where(active, memory, off),
            np.where(active, direct, off),
            np.where(active, direct, copy),
        ],
        -1,
    )


def policy(d, z, original, raw):
    out = gates(d, z, raw)
    oracle = out["swapped"] ^ np.array([False, True])
    votes = []
    for i, (o, r) in enumerate(zip(original, raw, strict=True)):
        match(o, r)
        x = o["logits"][1].reshape(3, 32, -1, 2)[:, src.ITEMS].reshape(3, 512, 2)
        routes = np.concatenate([out["gates"][i], oracle[..., None]], -1)
        votes.append(
            np.stack(
                [
                    choices(a, z["fixed"][src.ITEMS], g)
                    for a, g in zip((x, r["logits"]), routes, strict=True)
                ]
            )
        )
    return dict(out, votes=np.stack(votes), methods=np.asarray(METHODS))


def report():
    d = io.load(src.DEST, PINS[7469])
    z = io.load(src.prior.file(7466, "policy"), PINS[7466])
    original = [
        io.load(src.prior.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7464)
    ]
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7470)]
    return {
        "run": 7472,
        "registration": REG,
        "sources": [PINS[n] for n in [7464, 7465, 7466, 7469, 7470, 7471]],
        "layout": "Model, mapping, item, style, language, slip, requested name, world, gate, reader. Readers use internal/off, cosine/off, cosine/copy. Last gate is a labeled reference only.",
    }, policy(d, z, original, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
