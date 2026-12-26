"""R6119. Audit exact similarity boundaries, observed corrections and acceptance."""

from difflib import SequenceMatcher
from fractions import Fraction

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_select_align as aligned
import rtm_repair_select_detail as detail

score = detail.score
plan = detail.plan
io = plan.io
PINS = plan.PINS
data = plan.data


def ratio(x, y):
    n = sum(
        block.size
        for block in SequenceMatcher(
            None, str(x), str(y), autojunk=False
        ).get_matching_blocks()
    )
    return Fraction(2 * n, len(x) + len(y))


def reader(i, a, v):
    raw = io.load(data.file(6111 + i, "select-" + data.MODELS[i]), PINS[6111 + i])
    ids = raw["reverse"][:144].reshape(12, 6, 2)
    points = raw["mlpInput"][ids].astype(float).mean(2)
    dist = [np.square(points[:, 2:] - points[:, j, None]).sum(-1) for j in (0, 1)]
    denom = np.square(points[:, 0, None] - points[:, 1, None]).sum(-1)
    proj = np.divide(
        dist[1] - dist[0], denom, out=np.zeros_like(dist[0]), where=denom > 1e-12
    ).clip(-1, 1)
    approx = raw["signals"][:, 1].reshape(12, 4)
    np.testing.assert_allclose(approx, proj, atol=1e-6, rtol=0)
    for k, j in np.ndindex(12, 4):
        row = a["messages"][k]
        a1, a2 = [ratio(row[j + 2], text) for text in row[:2]]
        mode = 0
        if max(a1, a2) >= Fraction(4, 5) and abs(a1 - a2) >= Fraction(1, 10):
            mode = (
                2 if (a1 - a2) * float(proj[k, j]) > 0 and abs(proj[k, j]) >= 0.1 else 1
            )
        if mode != v["mode"][i, k, j]:
            raise ValueError("Incorrect routing relative to exact matches")
        if mode == 0 and v["selectedChanged"][i, k * 4 + j]:
            raise ValueError("Off state retained a write")
    for key in ("states", "written", "selectedStates", "selectedScores"):
        np.testing.assert_array_equal(raw[key][0], raw[key][-1])
    if not raw["ordinaryMode"].any():
        np.testing.assert_array_equal(raw["ordinaryRouted"], raw["general_logits"][1])
    return abs(proj - approx).max()


def inspect(v, raw, z):
    target = z["target"]
    for prefix, site in (("", "buy"), ("fixed_", "fixed")):
        expected = np.where(v[site], target, v["prob"] >= 0.5)
        np.testing.assert_array_equal(expected, raw[prefix + "fix"] == 0)
        np.testing.assert_array_equal(
            raw[prefix + "probe"] == "", (target & v[site]).any(-1)
        )
        np.testing.assert_array_equal(expected == target, raw[prefix + "exact"])
    for key, x in score.independent.verify(
        v["prob"],
        v["buy"],
        raw["exact"],
        raw["fixed_exact"],
        target,
        z["far"],
        v["mode"],
    ).items():
        np.testing.assert_array_equal(x, z[key])


def links(v, raw, z, target):
    np.testing.assert_array_equal(raw["choice"] == target, raw["exact"])
    np.testing.assert_array_equal(raw["probe"] == "", raw["yes"])
    for m, h, k in np.ndindex(raw["yes"].shape):
        sc = v["separate"][h]
        chosen = max(
            (j for j in range(4) if not sc[j]),
            key=lambda j: abs(v["p"][m, 0, h, k, j] - v["q"][m, 0, h, k, j]),
        )
        y = raw["yes"][m, h, k]
        if y != target[k, chosen] or chosen != v["selected"][m, h, k]:
            raise ValueError("Bad shared observation")
        link = tuple(v["cards"][h, k, chosen])
        for j in range(4):
            ref = tuple(v["cards"][h, k, j])
            sign = (
                0 if link[0] == link[1] else int(link == ref) - int(link == ref[::-1])
            )
            if sign != raw["orientation"][m, h, k, j]:
                raise ValueError("Unknown link used")
            for r in range(5):
                a, b = [v[t][m, r, h, k] for t in ("p", "q")]
                flip = b[chosen] > a[chosen] if y else 1 - b[chosen] > 1 - a[chosen]
                item = a[j] >= 0.5
                hard = (b if flip else a)[j] >= 0.5
                opposite = (a if flip else b)[j] >= 0.5
                copy = {1: hard, -1: opposite, 0: item}[sign]
                choices = [item, hard, copy, item, hard]
                if sc[j]:
                    choices[1:4] = [v["prob"][m, 3, k, j] >= 0.5] * 3
                if chosen == j:
                    choices = [y] * 5
                if not np.array_equal(choices, raw["choice"][m, r, :, h, k, j]):
                    raise ValueError("Invalid repair propagation")
    audit = aligned.previous.independent
    results = audit.verify(raw["exact"][:, :, [0, 4, 3, 2]])
    counts = raw["exact"][:, 0, 1:3, 16:].sum((-3, -1))
    extra = audit._clear(counts[:, 1] - counts[:, 0], 5)
    results["passed"] = results["candidate"] & extra
    for k, x in results.items():
        np.testing.assert_array_equal(z[k], x)


def main():
    modules = {
        6110: data,
        6113: plan,
        6114: score.actions,
        6115: score,
        6116: aligned.actions,
        6117: aligned,
        6118: detail,
    }
    for n, mod in modules.items():
        replay.compare(mod.DEST, PINS[n], mod.report()[1])
    a, v, raw, z, copies, result, _ = [
        io.load(mod.DEST, PINS[n]) for n, mod in modules.items()
    ]
    gap = max(reader(i, a, v) for i in (0, 1))
    inspect(v, raw, z)
    links(v, copies, result, z["target"])
    print("Max projection error", gap, "select", z["passed"], "unique", z["unique"])
    print(
        "Verified",
        copies["yes"].size,
        "shared inspections and",
        copies["choice"].size,
        "repairs. Alignment",
        result["passed"],
        "unique",
        result["unique"],
    )


if __name__ == "__main__":
    main()
