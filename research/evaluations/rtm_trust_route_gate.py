"""R1312. Decide whether to verify now at the first difference between two stops."""

import numpy as np
import rtm_trust_route_bound as route
import torch

study, b, digest = route.study, route.b, route.digest
PATH = study.reserve.win.root / "rtm-autoresearch-1312-gate.json.gz"
LOCK = "d5428bf2c73562c13d8ec5f854a697070cf0743b69eedff5a142c5f3c6144b99"
PRIMARY = "budget_value5"


def first(row):
    for j in range(7):
        conflict = bool(row["conflict"][j])
        risk = float(row["risk"][j])
        if conflict or risk >= 0.25:
            return {
                "index": j,
                "earlyC": conflict,
                "tie": conflict and risk >= 0.25,
                "risk": risk,
                "value": float(row["value"][j]),
            }
    return {"index": 7, "earlyC": True, "tie": True, "risk": None, "value": None}


def gates(records):
    active = np.array([not r["tie"] for r in records])
    early = np.array([r["earlyC"] for r in records])

    def choose(now):
        return (~active | (early == now)).astype(int).tolist()

    fixed = {"early": choose(True), "late": choose(False)}
    sweep = {}
    for name, thresholds in [
        ("risk", [(10, 0.1), (50, 0.5)]),
        ("value", [(1, 0.0001), (5, 0.0005), (10, 0.001)]),
    ]:
        x = np.array([r[name] if not r["tie"] else 0 for r in records])
        for k, t in thresholds:
            fixed[name + str(k)] = choose(x >= t)
        # Distinct observed values plus a finite cut above the maximum include
        # both constant choices. Ties in stopping time always use C.
        for t in np.unique(np.r_[x[active], 1.1]):
            for side, mask in [("ge", x >= t), ("lt", x < t)]:
                sweep.setdefault(name, []).append([float(t), side, choose(mask)])
    return fixed, sweep


def prepare():
    grid = b.fresh.read(route.PATH)
    options = b.fresh.read(study.choice.PATH)
    doc = b.fresh.read(study.PATH)
    assert digest(grid) == LOCK and digest(doc) == grid["source"] == route.LOCK
    assert digest(options) == study.reserve.win.signed.LOCK
    records = [first(r) for r in options["entries"]]
    for x, r in zip(records, options["entries"], strict=True):
        c, d = (r["pick"][k] for k in study.NAMES)
        assert (
            x["index"] == min(c, d) and x["tie"] == (c == d) and x["earlyC"] == (c <= d)
        )
    fixed, sweep = gates(records)
    assert grid["names"] == route.ORDER
    ok = np.array(grid["grid"])[..., 0].astype(bool)
    candidates = {tuple(v) for v in fixed.values()}
    candidates.update(tuple(v) for values in sweep.values() for _, _, v in values)
    flags = np.array(sorted(candidates), dtype=bool)
    for i in range(4):
        for j in range(4, 8):
            paths = np.where(flags, i, j)
            assert ok[np.arange(64), paths[:, ::2], paths[:, 1::2]].all()
    return {
        "run": 1312,
        "grid": LOCK,
        "first": records,
        "fixed": fixed,
        "sweep": sweep,
        "unique": len(flags),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), doc["unique"], sum(not x["tie"] for x in doc["first"]))
