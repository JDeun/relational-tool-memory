"""R6105. Recompute field choices, hidden-space contrasts and both acceptance gates."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_conflict_verify as conflict
import rtm_repair_source_detail as detail
import rtm_repair_verify as old

score = detail.score
plan = score.plan
fresh = plan.fresh
io = score.io
PINS = score.PINS


def check_reader(i):
    name = fresh.MODELS[i]
    x = io.load(fresh.file(6097 + i, "fresh-" + name), PINS[6097 + i])
    idx = x["reverse"][:144].reshape(12, 6, 2)
    points = x["mlpInput"][idx].astype(np.float64).mean(2)
    first, other = points[:, 0, None], points[:, 1, None]
    d0, d1 = (((points[:, 2:] - point) ** 2).sum(-1) for point in (first, other))
    denom = ((first - other) ** 2).sum(-1)
    geom = np.divide(d1 - d0, denom, out=np.zeros_like(d1), where=denom > 1e-12).clip(
        -1, 1
    )
    np.testing.assert_allclose(geom.ravel(), x["signals"][:, 1], atol=1e-6, rtol=0)
    trained = io.load(fresh.file(6082 + i, "fit-" + name), PINS[6082 + i])
    direct, _ = plan.external(trained, trained["signals"], trained["score"][3])
    np.testing.assert_allclose(direct[0], trained["score"][4:], atol=1e-5, rtol=1e-5)
    return abs(geom.ravel() - x["signals"][:, 1]).max()


def check_baseline(v, raw, z):
    for j, pair in enumerate(fresh.tools()):
        old.inspect_history(pair, fresh.schedule()[j], v, raw, j)
    target = z["target"]
    for k, val in old.check.verify(
        v["prob"], v["buy"], raw["exact"], target, z["far"]
    ).items():
        np.testing.assert_array_equal(z[k], val)
    inside, off = v["conflict_prob"][:, :, 0], v["conflict_prob"][:, :, 1]
    conflict.verify(
        {"prob": v["conflict_prob"], "buy": v["conflict_buy"]},
        {
            "exact": raw["conflict_exact"],
            "bound": z["ceiling"],
            "before": z["initial"],
            "correct": z["crossed"],
            "candidate": z["conflictGate"],
            "useful": (((inside >= 0.5) == target) & ((off >= 0.5) != target)).sum(
                (-2, -1)
            ),
            "harmful": (((inside >= 0.5) != target) & ((off >= 0.5) == target)).sum(
                (-2, -1)
            ),
        },
        target,
    )


def check_choice(v, raw, target, restricted):
    prefix, field = ("", "selected") if restricted else ("free_", "unrestricted")
    actual = raw[prefix + "probe"][raw[prefix + "probeIndex"]] == ""
    choices = raw[prefix + "choice"]
    np.testing.assert_array_equal(raw[prefix + "exact"], choices == target)
    for idx in np.ndindex(actual.shape):
        m, r, h, k = idx
        a, b = v["p"][idx], v["q"][idx]
        separate = v["separate"][h]
        allowed = [j for j in range(4) if not (restricted and separate[j])]
        chosen = max(allowed, key=lambda j: abs(a[j] - b[j]))
        canonical = v["paired"][m, :, r, k]
        if chosen != max(allowed, key=lambda j: abs(canonical[0, j] - canonical[1, j])):
            raise ValueError("Corruption changed inspection site")
        y = actual[idx]
        if chosen != v[field][idx] or y != target[k, chosen]:
            raise ValueError("Probe or observation mismatch")
        e, f = (x[chosen] if y else 1 - x[chosen] for x in (a, b))
        w = f / (e + f) if e + f else 0.5
        if abs(raw[prefix + "weight"][idx] - w) > 1e-12 or raw[prefix + "reverse"][
            idx
        ] != (f > e):
            raise ValueError("Incorrect update orientation")
        item = a >= 0.5
        hard = (b if f > e else a) >= 0.5
        item[chosen] = hard[chosen] = y
        if restricted:
            off = v["prob"][m, 3, k] >= 0.5
            expected = [
                item,
                hard,
                np.where(separate, item, hard),
                np.where(separate, off, hard),
            ]
        else:
            soft = ((1 - w) * a + w * b) >= 0.5
            soft[chosen] = y
            expected = [item, hard, soft]
        if not np.array_equal(expected, choices[m, r, :, h, k]):
            raise ValueError("Wrong propagation")


def main():
    modules = {
        6096: fresh,
        6099: plan,
        6100: score.baseline,
        6101: detail.replication,
        6102: score.actions,
        6103: score,
        6104: detail,
    }
    for n, mod in modules.items():
        replay.compare(mod.DEST, PINS[n], mod.report()[1])
    v, baseline, z, raw, out = (
        io.load(modules[n].DEST, PINS[n]) for n in range(6099, 6104)
    )
    gap = max(check_reader(i) for i in range(2))
    check_baseline(v, baseline, z)
    for restricted in (True, False):
        check_choice(v, raw, z["target"], restricted)
    for k, val in score.independent.verify(raw["exact"]).items():
        np.testing.assert_array_equal(out[k], val)
    print(
        "Max projection error",
        gap,
        "inspections",
        2 * v["selected"].size,
        "repairs",
        raw["exact"].size + raw["free_exact"].size,
    )
    print(
        "Replication",
        z["improved"],
        "conflict",
        z["conflictGate"],
        "update",
        out["candidate"],
        "unique",
        out["unique"],
    )


if __name__ == "__main__":
    main()
