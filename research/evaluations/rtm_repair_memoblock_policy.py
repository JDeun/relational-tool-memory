"""R7602. Suppress writes based on the request before reading model outputs."""

import numpy as np
import rtm_repair_memofit_policy as prior

io, PINS, src = prior.io, prior.PINS, prior.src
REG = "6a49590f0c5c5b84a81c4a3baf2c8f54f0220eb0"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoblock-{label}.json"


DEST = file(7602, "policy")


def normalize(x):
    x = x.astype(float)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or norm.min() <= 0:
        raise ValueError("Invalid prototype")
    return x / norm


def masks(d, r, name):
    ref = normalize(normalize(r["referenceH"]).mean(0))
    anchor = d[name + "_anchor"]
    ends = d[name + "_endings"]

    def allowed(h, ids, length):
        x = normalize(h)
        end = ids[np.arange(len(x)), length[: len(x)] - 1]
        return np.stack(
            [np.ones(len(x), bool), np.isin(end, ends), x @ anchor > x @ ref]
        )

    return allowed(r["stressH"], r["stressIds"], r["stressLength"]), allowed(
        r["h"], r["neutral"], r["tokens"]
    )


def decisions(r, admit):
    # Never edit a blocked display, even if its counterpart is accepted.
    x = np.where(admit[None, None, None, :, None], r["logits"][:, :, 0], r["off"])
    a = prior.gap(x.reshape(7, 3, 2, 32, 2, 2, 2, 2, 2, 2)).transpose(
        3, 4, 5, 6, 7, 2, 0, 1
    )
    off = prior.gap(r["off"].reshape(32, 2, 2, 2, 2, 2, 2))
    return prior.choose(np.stack([a - off[..., None, None, None], a], -1))


def policy(d, raw, z):
    stress, tool = [
        np.stack(v)
        for v in zip(
            *(masks(d, r, name) for r, name in zip(raw, src.MODELS, strict=True)),
            strict=True,
        )
    ]
    arms = []
    for m in range(3):
        v = np.stack([decisions(r, t[m]) for r, t in zip(raw, tool, strict=True)])
        arms.append(prior.bank(prior.functions(v)))
    np.testing.assert_array_equal(arms[0], z["actions"][..., [0, 5]])
    return {
        "open": stress,
        "tool": tool,
        "choices": np.stack(arms, axis=1),
        "gate": z["gate"][..., 0],
    }


def report():
    d = io.load(src.DEST, PINS[7596])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7597)]
    z = io.load(prior.DEST, PINS[7599])
    return {
        "run": 7602,
        "registration": REG,
        "sources": [PINS[i] for i in (7596, 7597, 7598, 7599)],
        "layout": "Masks by model, always/final token/hidden state, then prompt. Choices use R7599 action order, displacement and final logit.",
    }, policy(d, raw, z)


if __name__ == "__main__":
    io.save(DEST, *report())
