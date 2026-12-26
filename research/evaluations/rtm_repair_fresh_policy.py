"""R6226. Commit observable-only repair directions for the new native calls."""

import json

import numpy as np
import rtm_repair_fresh_contrast as run
import rtm_repair_fresh_data as data
import rtm_repair_triplet_policy as old
import rtm_repair_write_actions as writes

io = data.io
PINS = data.PINS
DEST = data.file(6226, "fresh-policy")
READERS = (
    "contrast",
    "hard",
    "episode",
    "relation",
    "off",
    "external",
    "logistic",
    "outside",
    "counts",
    "double",
    "twoReads",
)


def model(i):
    n = 6224 + i
    name = old.MODELS[i]
    path = data.file(n, "fresh-" + name)
    z = io.load(path, PINS[n])
    m = json.loads(path.read_text())
    if (
        m["registration"] != data.REG
        or m["run"] != n
        or m["name"] != name
        or m["revision"] != old.fitted(i)[1]["revision"]
        or m["sources"] != [PINS[6223], PINS[6171 + i]]
        or tuple(m["modes"]) != run.MODES
        or tuple(x["seed"] for x in m["details"]) != old.SEEDS
    ):
        raise ValueError("Model mismatch")
    ok = []
    for info in m["details"]:
        for pre in data.COHORTS:
            y = info[pre]
            if y["live"][0] != 18:
                raise ValueError("Missing full model observations")
            ok.append([y["live"][1], y["offGap"], y["ratio"]])
    if (
        not (np.asarray(ok) <= [0.001, 0.001, 0.20001]).all()
        or z["general_flipCount"][:, :, 1].any()
        or z["general_maxLogit"][:, :, 1].max() > 0.001
    ):
        raise ValueError("Failed controls")
    return z, np.asarray(ok)


def choices(score, outside, count):
    # Margins: seed, model, mode, row. Return choice for reverse, tied, normal.
    direct = count**2 / (count**2 + (1 - count) ** 2)
    modes = ([0, 1, 2], [3, 1, 4], [5, 1, 6], [7, 1, 8], [1, 1, 1])
    internal = [score[:, :, idx] >= 0 for idx in modes]
    extras = [
        score[:, :, 4],
        outside[:, :, 0],
        outside[:, :, 1],
        count - 0.5,
        direct - 0.5,
        score[:, :, 4] - score[:, :, 3],
    ]
    arms = internal + [
        np.broadcast_to(z, extras[0].shape)[:, :, None, :]
        * np.array([-1, 0, 1])[:, None]
        >= 0
        for z in extras
    ]
    return np.stack(arms, 2), direct


def report():
    a = io.load(data.DEST, PINS[6223])
    table = io.load(old.DEST, PINS[6173])
    rows = [model(i) for i in (0, 1)]
    out = {
        "controls": np.stack([g for z, g in rows]),
        "general": np.stack([z["general_flipCount"] for z, g in rows]),
        "lost": np.stack([z["general_lostCount"] for z, g in rows]),
    }
    for pre in data.COHORTS:
        keys, bins = old.encode(a, pre)
        count = old.counts.predict(keys, bins, table)
        score = np.stack([writes.margin(z[pre + "_logits"]) for z, g in rows], 1)
        ext = np.stack([z[pre + "_external"] for z, g in rows], 1)
        y, p = choices(score, ext, count)
        if y.shape != (2, 2, len(READERS), 3, len(count)) or not np.isfinite(ext).all():
            raise ValueError("Incorrect forecast dimensions")
        out[pre + "_choice"] = y
        out[pre + "_p"] = p
        out[pre + "_score"] = score
    return {
        "run": 6226,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6223, 6224, 6225, 6171, 6172, 6173)],
        "readers": READERS,
        "layout": "Choice by seed, model, reader, reverse/tied/normal, visible observation. The calibrated count estimate p supplies identical evidence for the direction filters. General checks by model, seed, forced mode and base/off/forced.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
