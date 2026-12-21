"""R6423. Sensitivity to ticket language and resampling six tool families."""

import numpy as np
import rtm_repair_reweight_split as split
from rtm_repair_focus_audit import hit, resolved

score = split.score
io = score.io
PINS = score.PINS
REG = "3612c4f7d4ed6784c724842fbc7c1ae019df0e4c"
DEST = score.data.file(6423, "cluster")
EXTERNAL = (3, 5)
CONTRASTS = ("evidence", "combined", "paired", "external")


def ticket_values(z, q, d, v, p, topic):
    counts = 32
    endpoints = []
    for w in (z["weight"], z["weight"][d["switch"]]):
        cell = score.branch_mass(z, q["reply"][0], w / w.sum())
        dist = score.table(v, counts, cell)
        endpoints.append(dist[..., 0] - dist[..., 1])
    by_grid = []
    mean = p["choice"].mean(1)
    for grid in (score.GRID, split.GRID):
        mass = np.stack([resolved(hit(r), counts) for r in grid])
        weights = np.stack([mass * (1 - grid[:, None]), mass * grid[:, None]]).mean(1)
        signed = np.einsum("bj,bjacu->acu", weights, np.stack(endpoints))
        corr = np.einsum("mhtu,acu->mhact", mean, signed, optimize=True)
        by_grid.append(0.61375 + 0.21375 * corr * (1 - 2 * topic))
    return np.stack(by_grid, 1)


def contrasts(values):
    actual = values[:, :, 0, 1, 1]
    base = values[:, :, 0, 0, 0]
    selected = values[np.arange(2), :, EXTERNAL, 1, 1]
    return np.stack(
        [
            values[:, :, 0, 0, 1] - base,
            actual - base,
            values[:, :, 11, 1, 1] - actual,
            actual - selected,
        ],
        2,
    )


def sensitivity(by_tool):
    draws = np.indices((6,) * 6).reshape(6, -1).T
    means = by_tool[..., draws].mean(-1)
    bounds = np.moveaxis(np.quantile(means, [0.025, 0.975], axis=-1), 0, -1)
    omit = (by_tool.sum(-1, keepdims=True) - by_tool) / 5
    return {"bounds": bounds, "omit": omit, "wins": (by_tool > 1e-12).sum(-1)}


def report():
    _, z, q, _, d, v, a, p = score.inputs()
    raw = io.load(score.DEST, PINS[6419])
    if tuple(score.policy.HEADS[i] for i in EXTERNAL) != ("subtract", "sum"):
        raise ValueError("Precommitted reader")
    values = ticket_values(z, q, d, v, p, raw["topic"])
    delta = contrasts(values)
    pair = delta[..., raw["pairs"]].mean(-1)
    family = a["family"][raw["pairs"]]
    np.testing.assert_array_equal(family, np.repeat(np.arange(6), 8).reshape(24, 2))
    tool = pair.reshape(2, 2, len(CONTRASTS), 6, 4).mean(-1)
    lang = np.stack([delta[..., raw["language"] == j].mean(-1) for j in (0, 1)], -1)
    check = sensitivity(tool)
    checks = np.stack(
        [
            tool[:, :, 3].mean(-1) >= 0.01 - 1e-12,
            check["bounds"][:, :, 3, 0] > 1e-12,
            check["omit"][:, :, 3].min(-1) > 1e-12,
        ],
        -1,
    )
    return {
        "run": 6423,
        "registration": REG,
        "sources": [PINS[n] for n in (6378, 6401, 6407, 6412, 6413, 6418, 6419, 6422)],
        "contrasts": CONTRASTS,
        "layout": "Two seeds averaged by ticket. Deltas by model, drift grid, contrast, then pair/tool/language (English, Korean). Bounds use 46656 equally likely tool resamples. External comparator selected using earlier tickets.",
    }, {
        "values": values,
        "delta": delta,
        "pair": pair,
        "tool": tool,
        "language": lang,
        "checks": checks,
        **check,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
