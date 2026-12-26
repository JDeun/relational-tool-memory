"""R6092. Contrast two orientations of the same retrieved repair records."""

import numpy as np
import rtm_repair_conflict_plan as conflict
import torch

old = conflict.old
data = old.data
PINS = old.PINS
io = data.io
REG = "8d641fec3fe36c78e2615810ac026a6c2af1da2a"
DEST = data.file(6092, "shared-plan")
READERS = ("joint", "lexical", "projection", "logistic", "outside")
RULES = ("separation", "conflict")
POLICIES = ("item", "hard", "soft")
WORLDS = ("clean", "allSwapped", "oneSwapped", "oneClean")


def orientations(i, v):
    raw = io.load(data.file(6082 + i, "fit-" + data.MODELS[i]), PINS[6082 + i])
    episode = torch.from_numpy(raw["signals"])
    base = torch.from_numpy(raw["score"][3]).float()
    scaled = base / base[:32].square().mean().sqrt().clamp_min(1e-7)
    scores = []
    for sign in (1, -1):
        z = torch.cat((episode * sign, scaled[:, None]), 1)

        def layer(prefix, x=z):
            w, b = (
                torch.from_numpy(raw[prefix + suffix]) for suffix in ("weight", "bias")
            )
            return torch.nn.functional.linear(x, w, b)

        logistic = layer("logistic_").flatten()
        out = layer("outside_2.", layer("outside_0.").tanh()).flatten()
        direct = torch.stack([*(episode.T * sign), logistic, out]).double().numpy()
        if sign == 1:
            np.testing.assert_allclose(direct, raw["score"][4:], rtol=1e-5, atol=1e-5)
        scores.append(direct[:, 48:])
    prob = old.sigmoid(np.stack(scores) * v["slope"][i, None, 4:, None]).reshape(
        2, 4, 12, 4
    )
    np.testing.assert_allclose(prob[0], v["prob"][i, 4:], rtol=0, atol=1e-5)
    prob[0] = v["prob"][i, 4:]
    return np.concatenate([v["revision"][i, :2, None], prob], 1)


def decisions(p, q, off):
    if not np.all((p >= 0) & (p <= 1) & (q >= 0) & (q <= 1)):
        raise ValueError("Invalid alternative forecasts")
    first = np.abs(p - q).argmax(-1)
    flip = (p >= 0.5) != (off >= 0.5)
    priority = np.where(flip, np.abs(p - 0.5) + np.abs(off - 0.5), -1.0)
    second = np.where(flip.any(-1), priority.argmax(-1), np.abs(p - 0.5).argmin(-1))
    return np.stack([first, second], 2)


def report():
    v = io.load(old.DEST, PINS[6084])
    source = np.stack([orientations(i, v) for i in range(2)])
    mask = np.concatenate(
        [
            np.zeros((1, 4), bool),
            np.ones((1, 4), bool),
            np.eye(4, dtype=bool),
            ~np.eye(4, dtype=bool),
        ]
    )
    bit = mask[:, None, :]
    a, b = source[:, :, :, None].swapaxes(0, 1)
    p, q = np.where(bit, b, a), np.where(bit, a, b)
    off = v["prob"][:, None, None, 3]
    selected = decisions(p, q, off)
    # Same selections as the previous trial at both common orientations.
    previous = io.load(conflict.DEST, PINS[6089])
    np.testing.assert_array_equal(
        selected[:, 0, 1, :2], previous["buy"][:, :2, 3].argmax(-1)
    )
    return {
        "run": 6092,
        "registration": REG,
        "readers": READERS,
        "selectors": RULES,
        "worlds": WORLDS,
        "sources": [PINS[n] for n in (6082, 6083, 6084, 6089)],
        "layout": "Forecasts by model, reader, ten patterns (clean, swapped, each single swap and its complement), pair and case. Selected includes selector axis before pattern. No pattern labels supplied to selectors.",
    }, {"p": p, "q": q, "selected": selected, "off": v["prob"][:, 3], "mask": mask}


if __name__ == "__main__":
    io.save(DEST, *report())
