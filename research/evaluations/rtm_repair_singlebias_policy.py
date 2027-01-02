"""R6907. Read a single observed display with training-only language offsets."""

import numpy as np
import rtm_repair_dispatch_data as d
import rtm_repair_dispatch_policy as earlier

io, PINS = d.io, d.PINS
REG = "56f8d0d4cffd435d1b2a3503a269325cec002e04"
METHODS = (
    "internal",
    "off",
    "literal",
    "route",
    "lexical",
    "strong",
    "paired_off",
    "tangent",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-singlebias-{label}.json"


DEST = file(6907, "policy")


def language(prompts):
    if prompts.shape != (96, 2):
        raise ValueError("Incomplete prompts")
    line = np.array([x.splitlines()[2] for x in prompts.flat]).reshape(prompts.shape)
    ko = np.char.startswith(line, "요청: ")
    en = np.char.startswith(line, "Request: ")
    if (
        not (ko ^ en).all()
        or not (line[:, 0] == line[:, 1]).all()
        or not (ko[:, 0].reshape(2, 48).sum(1) == 24).all()
    ):
        raise ValueError("Missing or unbalanced languages")
    return ko[:, 0].astype(int)


def margin(x):
    return x[..., 0].astype(float) - x[..., 1].astype(float)


def canonical(v):
    if v.shape != (48, 2, 4):
        raise ValueError("Invalid sign panel")
    return np.stack((v[:, 0], v[:, 1][:, earlier.SWAP]))


def forecast(raw, lang, lex):
    base = margin(raw["base"])
    train = np.array([base[:48][lang[:48] == i].mean() for i in range(2)])
    offset = train[lang[48:]][None, :, None]
    off = base[48:].T[..., None]
    signed = canonical(margin(raw["signed"]))
    literal = canonical(margin(raw["literal"]))
    r = margin(raw["route"]).T * np.array([1, -1])[:, None]
    direct = np.stack([earlier.route(z) for z in r])
    g = raw["gradient"][48:].astype(float)
    unit = raw["unit"].astype(float)
    a = (g[:, :, 0] + g[:, :, 1]) @ unit[0]
    b = (g[:, :, 0] - g[:, :, 1]) @ unit[1]
    tangent = canonical(np.stack((-a, -b, b, a), -1))
    scores = []
    for s in (0, 1):
        strong = np.broadcast_to(d.SIGNS[:, s], signed.shape)
        match = np.where(abs(lex[:, None]) <= 1e-12, strong, earlier.route(lex))
        scores.append(
            np.stack(
                [
                    signed - offset,
                    np.broadcast_to(off - offset, signed.shape),
                    literal - offset,
                    direct,
                    match,
                    strong,
                    signed - off,
                    tangent,
                ]
            )
        )
    z = np.stack(scores, axis=2)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite response")
    choice = (z > 1e-12).astype(np.int8) - (z < -1e-12).astype(np.int8)
    return train, signed, choice


def report():
    data = io.load(d.DEST, PINS[6898])
    lang = language(data["prompt"])
    lex = earlier.lexical(data["route"][48:, 0])
    answers = [
        forecast(io.load(d.file(n, m), PINS[n]), lang, lex)
        for n, m in enumerate(d.MODELS, 6899)
    ]
    offset, signed, choice = (np.stack(x) for x in zip(*answers, strict=True))
    return {
        "run": 6907,
        "registration": REG,
        "sources": [PINS[i] for i in (6898, 6899, 6900)],
        "methods": METHODS,
        "layout": "Reuse R6898 fixtures for diagnosis. Per model, reader, individual display, strong tool, request and canonical signs. Equal prior over displays only at grading. Training-language offsets use both displays of the 48 training tickets. Last two readers require a second pass or gradients.",
    }, {"offset": offset, "raw": signed, "choice": choice, "lang": lang[48:]}


if __name__ == "__main__":
    io.save(DEST, *report())
