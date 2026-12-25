"""Local check of private state files. Report only aggregates and content digests."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_grid_pass as w
import rtm_repair_memodaydory_grid_study as analysis
from rtm_repair_memodaydory_grid_train import weights
from rtm_repair_memodaydory_site_fit import _unit


def changed(a, b):
    return int((a != b).any(axis=-1).sum())


def summary(v):
    return [float(x) for x in np.quantile(v, [0, 0.5, 1])]


def support(p):
    tau = p["tau"]
    if not np.array_equal(p["q"], p["restored"]):
        raise ArithmeticError("Nonreversible signal")
    return {
        "trust": summary(tau),
        "zeroTrust": int((tau == 0).sum()),
        "zeroSignal": int((p["q"] == 0).sum()),
        "badSignalChanges": int((p["bad"] != p["q"]).sum()),
        "signChanges": int(((p["bad"] > 0) != (p["q"] > 0)).sum()),
        "tauByTool": [
            float(tau[(p["layout"] // 4 == t).repeat(2, axis=1)][0]) for t in range(8)
        ],
    }


def stats(raw, p):
    pos = raw["positive"]
    pre = raw["pre_positive"]

    def different(k):
        return {
            "new19": changed(pre, raw["pre_" + k]),
            "after20": changed(pos, raw[k]),
            "changedVerdicts": int(
                (raw["bits"][:, 0] != raw["bits"][:, w.ARMS.index(k)]).sum()
            ),
        }

    def cos(x, y):
        return np.sum(_unit(x.astype(float)) * _unit(y.astype(float)), axis=-1)

    cs = cos(pre, raw["h19"])
    e = cos(pos, raw["h20"])

    def unit(x):
        return _unit(x.astype(float))

    gap = unit(pos) - unit(raw["erase"])
    lengths = raw["lengths"]

    def margins(k):
        return raw["scores"][:, w.ARMS.index(k)]

    result = {
        "routing": {k: different(k) for k in w.BRANCHES},
        "agreement19": summary(cs),
        "agreement20": summary(e),
        "gapToNeutral": summary(np.linalg.norm(gap, axis=2)),
        "deployedMismatch": changed(pos, raw["deploy"]),
        "zeroReplayMismatch": int((raw["zeroMargin"] != raw["margin"]).sum()),
        "positiveRate": {k: int((margins(k) > 0).sum()) for k in w.ARMS},
        "changedFromCandidate": {
            k: int(((margins("positive") > 0) != (margins(k) > 0)).sum())
            for k in w.ARMS
        },
        "tokens": int(lengths.sum()),
        "padded": int(8 * lengths.max(axis=1).sum()),
        "signal": support(p),
    }
    result["reproduced"] = all(
        raw[k].tobytes() == raw[v].tobytes()
        for k, v in (
            ("positive", "deploy"),
            ("positive", "reapply"),
            ("pre_positive", "pre_reapply"),
            ("margin", "zeroMargin"),
        )
    )
    return result


def audit(folder, seal, targets):
    if w.io.sha(folder / "targets.json") != targets:
        raise ValueError("Target seal mismatch")
    meta = json.loads((folder / "pass.json").read_text())
    raw = w.io.load(folder / "pass.json", seal)
    if not meta.pop("torch") or meta != {
        **w.expected(),
        "raw": w.io.sha(folder / "pass.npz"),
    }:
        raise ValueError("Wrong worker")
    d, p, rows = analysis.inputs(folder)
    if d != w.decisions(p, raw, seal):
        raise ArithmeticError("Remote decision mismatch")
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ArithmeticError("Nonfinite archive")
    if w.io.sha(folder / "heads.npz") != w.PARAMS:
        raise ValueError("Changed parameters")
    heads = weights(folder.parent)
    with np.load(folder / "heads.npz", allow_pickle=False) as f:
        if set(f.files) != set(heads) or any(
            f[k].tobytes() != v.tobytes() for k, v in heads.items()
        ):
            raise ArithmeticError("Parameter recovery failed")
    for i in range(8):
        states = {k: v[i] for k, v in raw.items()}
        s = w.select(p, i)
        old = {k: states["old_" + k] for k in ("average", "proxy", "vote")}
        predicted = w.decide(states, s, heads, old)
        np.testing.assert_allclose(predicted, states["scores"], atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(predicted > 0, states["bits"])
        # Independent FP64 reference with untruncated operations on stored factors.
        x = _unit(states["h11"].astype(float))

        def branch(group, x=x):
            z = (x - heads["center"][group]) @ heads["left"][group].astype(float)
            change = heads["residual"][group] + z @ heads["right"][group].astype(float)
            return _unit(x + change) * heads["scale"][group]

        a, b = branch(0), branch(1)
        for key, q in (
            ("positive", s["q"]),
            ("reverse", -s["q"]),
            ("erase", np.zeros(8)),
            ("reapply", s["restored"]),
            ("single", s["single"]),
            ("corrected", s["bad"]),
            ("plus", np.ones(8)),
            ("minus", -np.ones(8)),
        ):
            expected = (a + b + (a - b) * q[:, None]) / 2
            norm = np.linalg.norm(expected, axis=1)
            rel = np.linalg.norm(expected - states["pre_" + key], axis=1) / norm
            if not np.isfinite(rel).all() or rel.max() > 1e-5:
                raise ArithmeticError("Wrong transition")
    result = analysis.evaluate(d, p, rows)
    diagnostics = stats(raw, p)
    return {
        "registration": w.REG,
        "pass": seal,
        "targets": targets,
        "diagnostics": diagnostics,
        "accuracyScreen": result["metrics"]["passes"] and diagnostics["reproduced"],
        "adoption": False,
        **result,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), *sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
