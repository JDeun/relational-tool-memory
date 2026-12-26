"""R6785. Match signed-off predictions against unmodified library returns."""

import numpy as np
import rtm_repair_handoff_data as src
import rtm_repair_switchboard_grade as grade

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6785, "score")
FREEZE = "942d0529c30ef29a8f8e7da9a299d7430711b978"
PIN = "45ec882280f58a8249f15c27e9372af3f8f53a626e44ca3a2c334a3e0c558af5"


def reference(w):
    requests, catalog = grade._catalog(w["book"])
    cells = grade.world.apply(w["source"], w["route"][[1, 4]], w["fresh"]).reshape(
        2, 6, 12, 96, 2, 2
    )
    key = 2 * cells[..., 0] + cells[..., 1]
    raw = []
    for case, f, p, t, s in np.ndindex(key.shape):
        v = int(w["variant"][f, p, t])
        a, b = cells[case, f, p, t, s]
        text, out = grade.tools.call(f, (int(a), int(b)), "target", v)
        if text != requests[f, v] or out != catalog[f, v, key[case, f, p, t, s]]:
            raise ValueError("Live target differs from catalog")
        raw.append(out)
    return {"key": key, "catalog": catalog, "target": np.array(raw).reshape(key.shape)}


def panel(w, u):
    g = src.stack([reference(src.unpack(w, j)) for j in range(4)])

    def hits(choice):
        if (
            choice.shape != (4, 4, 4, 6, 12, 96, 2)
            or choice.dtype.kind not in "iu"
            or not np.isin(choice, np.arange(4)).all()
        ):
            raise ValueError("Invalid prediction layout")
        exact = np.empty(choice.shape, bool)
        family = np.arange(6)[:, None, None, None]
        for i, order in enumerate(src.ORDERS):
            for j, kind in enumerate(order):
                target = g["target"][j, int(kind == "L")]
                for r in range(len(src.READERS)):
                    got = g["catalog"][
                        j, family, w["variant"][j, ..., None], choice[r, i, j]
                    ]
                    exact[r, i, j] = got == target
        return exact

    return g | {
        "exact": hits(u["choice"]),
        "bad": hits(u["badChoice"]),
        "fixed": hits(u["fixedChoice"]),
    }


def report():
    if PIN != PINS[6784]:
        raise ValueError("Frozen prediction changed")
    w = io.load(src.DEST, PINS[6783])
    u = io.load(src.file(6784, "predict"), PIN)
    return {
        "run": 6785,
        "registration": REG,
        "sources": [PINS[i] for i in (6783, 6784)],
        "freeze": PIN,
        "commit": FREEZE,
        "readers": src.READERS,
        "orders": src.ORDERS,
        "liveTargets": 2 * 4 * 2 * 6 * 12 * 96 * 2,
        "layout": "Target strings by panel, job, G/L, family, path, time and service. Each is reused across paired orders. Exact, bad and fixed add reader and order in place of scenario before job.",
    }, src.stack([panel(src.unpack(w, i), src.unpack(u, i)) for i in (0, 1)])


if __name__ == "__main__":
    io.save(DEST, *report())
