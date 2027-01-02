"""How marginal and paired Bayes actions diverge."""

import json

import rtm_repair_memodaydory_purplefinch as p


def conflicts():
    out = {}
    cells = {p.START}
    for n in range(8):
        for s in sorted(cells):
            a = p.signs(s, 0, 1, "single")
            b = p.signs(s, 0, 1, "pair")
            c = p.signs(s, 0, 1, "separate")
            if a != b and "joint" not in out:
                out["joint"] = {"state": s, "marginal": a, "joint": b}
            if s[0] == (0, 0) and a[0] != c[0] and "transfer" not in out:
                out["transfer"] = {"state": s, "marginal": a, "independent": c}
        if len(out) == 2:
            break
        cells = {p.update(s, k, z) for s in cells for k in p.TOOLS for z in (1, -1)}
    return out


def row(n):
    a = p.best(p.START, n, "single")[0]
    b = p.best(p.START, n, "pair")[0]
    assert a[0] >= b[0] and b[1] >= a[1]
    return {"n": n, "individual": p.fraction(a, n), "joint": p.fraction(b, n)}


if __name__ == "__main__":
    print(
        json.dumps(
            {"rows": [row(n) for n in range(8)], "conflicts": conflicts()},
            sort_keys=True,
        )
    )
