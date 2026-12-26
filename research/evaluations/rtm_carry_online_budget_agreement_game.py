"""R5014. Test a live sign split against the three-way conflict and all 40 guards."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_sign_conditioned as s

t = s.t
prior = s.prior
PANELS = prior.bound.SOURCES
BRANCHES = ("agree", "disagree")
POOLS = ("internal", "direct", "all")


def load(folder):
    assert t.sha(t.path("5004-joint-bound.json")) == prior.LOCK
    assert t.sha(t.path("5005-shared-conflict.json")) == s.LOCK
    ref = json.loads(t.path("5004-joint-bound.json").read_text())
    keys = ref["keys"]
    B, C, files = [], [], []
    for n in range(8):
        path = s.path(n, folder)
        with np.load(path) as z:
            assert int(z["run"]) == 5006 + n and str(z["registration"]) == s.REG
            assert tuple(z["groups"]) == s.GROUPS and z["keys"].tolist() == keys
            assert (
                tuple(z["arms"]) == t.ARMS
                and tuple(z["methods"]) == t.METHODS
                and tuple(z["modes"]) == t.MODES
            )
            assert str(z["parent"]) == ref["inputs"][n // 4]["hashes"][n % 4]
            assert (
                max(z["projection"], z["error"], z["full"]) < 1e-14
                and z["prefix"] < 1e-8
            )
            b, c = z["b"], z["c"].diagonal(axis1=-2, axis2=-1)
            assert b.shape == c.shape == (2, 8, 24, 3, 8, 8) and c.min() >= 0
            assert np.isfinite(b).all() and np.isfinite(c).all()
            B.append(b)
            C.append(c)
            files.append(t.sha(path))
    return keys, np.stack(B), np.stack(C), files


def pool(keys, B, C, rows):
    out = {}
    for r, mode in enumerate(t.MODES):
        for a, arm in enumerate(t.ARMS):
            for m, method in enumerate(t.METHODS):
                for g, group in enumerate(s.GROUPS):
                    for j in range(8):
                        tag = (
                            f"{method}/{arm}/{mode}/{group}/"
                            + t.setup.LABELS[j].split("/", 2)[2]
                        )
                        assert tag not in out
                        coefs = []
                        live = False
                        for panel, key in rows:
                            start = 4 * PANELS.index(panel)
                            idx = (
                                slice(start, start + 4),
                                r,
                                g,
                                keys.index(key),
                                a,
                                m,
                                j,
                            )
                            x, y = B[idx], C[idx]
                            if y.any():
                                live = True
                                coefs.append(sum(map(F, x)) / 4)
                            else:
                                assert not x.any()
                                coefs.append(F(0))
                        out[tag] = tuple(coefs) if live else None
    assert len(out) == 3072
    return out


def evaluate(cols, rows):
    result = {}
    for method in POOLS:
        data = {}
        for part in (*BRANCHES, "both"):
            raw = {
                k: v
                for k, v in cols.items()
                if (method == "all" or k.startswith(method + "/"))
                and (part == "both" or k.split("/")[3] == part)
            }
            active = {k: v for k, v in raw.items() if v is not None}
            rec = (
                prior.solve(active, rows)
                if active
                else {"status": "inactive", "tested": 0}
            )
            rec["excludedInactive"] = len(raw) - len(active)
            data[part] = rec
        for part in BRANCHES:
            if data[part]["tested"]:
                assert F(data["both"]["exactMargin"]) >= F(data[part]["exactMargin"])
        result[method] = data
    for part in (*BRANCHES, "both"):
        for method in POOLS[:2]:
            if result[method][part]["tested"]:
                assert F(result["all"][part]["exactMargin"]) >= F(
                    result[method][part]["exactMargin"]
                )
    return result


def report(folder):
    keys, b, c, files = load(folder)
    cases = {
        "three": [("R4920", k) for k in prior.ROWS],
        "joint": [(p, k) for p in PANELS for k in keys if not k.endswith("/all")],
    }
    assert len(cases["joint"]) == 40
    results = {}
    for name, rows in cases.items():
        cols = pool(keys, b, c, rows)
        results[name] = evaluate(cols, [p + "/" + k for p, k in rows])
    return {"run": 5014, "registration": s.REG, "files": files, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, default=t.ROOT)
    if not __debug__:
        parser.error("Assertions required")
    assert prior.bound.solver.test()
    print(
        json.dumps(
            report(parser.parse_args().folder),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
