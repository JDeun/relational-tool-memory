"""Evaluate only sealed discrete predictions. No fresh tool calls at evaluation."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_grid_call as c
import rtm_repair_memodaydory_grid_pass as job
import rtm_repair_memodaydory_grid_train as train
from rtm_repair_memodaydory_grid_bayes import posterior
from rtm_repair_memodaydory_grid_crosscheck import check
from rtm_repair_memodaydory_shift_metrics import score


def table(rows, p):
    y = np.full((8, 2, 2), -1, dtype=np.int8)
    first = np.zeros((8, 2), bool)
    held = [s["held"] for s in c.draw()]
    for stage in ("pilot", "targets"):
        for r in rows[stage]:
            t, x, k = r["t"], r["x"], r["k"]
            i = held[t].index(x)
            if y[t, i, k] != -1 or (p["pick"][t, i] == k) != (stage == "pilot"):
                raise ValueError("Bad pilot order")
            y[t, i, k] = int(r["y"])
            if stage == "pilot":
                first[t, i] = r["y"]
    if (y < 0).any():
        raise ValueError("Missing call")
    result = np.zeros((8, 8), bool)
    for (b, j), code in np.ndenumerate(p["layout"]):
        t, i = code // 4, code // 2 % 2
        for a in (0, 1):
            result[b, 2 * j + a] = y[t, i, a ^ p["flip"][t]]
    other = np.take_along_axis(y, 1 - p["pick"][..., None], axis=2)[..., 0].astype(bool)
    return result, first, other


def after(p, first, other):
    prob = np.take_along_axis(p["conditional"], first.astype(int)[..., None], axis=2)[
        ..., 0
    ]
    marginal = np.empty_like(prob)
    for t, i in np.ndindex(8, 2):
        joint = p["joint"][t, i]
        k = p["pick"][t, i]
        marginal[t, i] = joint.sum(axis=int(k))[1]
    choices = {
        "conditional": prob > 0.5,
        "copy": first,
        "opposite": ~first,
        "marginal": marginal > 0.5,
        "alwaysYes": np.ones_like(first),
        "alwaysNo": np.zeros_like(first),
    }
    return {
        "hits": {k: int((v == other).sum()) for k, v in choices.items()},
        "byTool": {k: (v == other).sum(axis=1).tolist() for k, v in choices.items()},
        "changed": int((choices["conditional"] != choices["marginal"]).sum()),
        "brier": {
            k: float(np.mean((v - other.astype(float)) ** 2))
            for k, v in (("conditional", prob), ("marginal", marginal))
        },
    }


def progress(rows):
    details = []
    for t in range(8):
        log = c.evidence(rows, t)
        entry = []
        for n in (8, 10, 12):
            mass = posterior(log[:n], 0)["mass"]
            inclusion = [
                float(mass[np.arange(16) & bit != 0].sum()) for bit in (8, 4, 2, 1)
            ]
            entry.append(
                {
                    "observations": n,
                    "optionChanges": sum(
                        a[2] != b[2] for a, b in zip(log[:n:2], log[1:n:2], strict=True)
                    ),
                    "topMasks": np.flatnonzero(mass == mass.max()).tolist(),
                    "topMass": float(mass.max()),
                    "factorProb": inclusion,
                }
            )
        details.append(entry)
    plans = []
    for plan, stage in (("plan1", "second"), ("plan2", "third")):

        def pick(t, plan=plan):
            entry = rows[plan][t]
            return next(a for a in entry["forecasts"] if a["x"] == entry["x"])

        pred = np.array([pick(t)["scores"] for t in range(8)])
        truth = np.array([a["y"] for a in rows[stage]]).reshape(8, 2)
        plans.append(
            {
                "stage": stage,
                "hits": int(((pred > 0) == truth).sum()),
                "brier": float(np.mean(((pred + 1) / 2 - truth.astype(float)) ** 2)),
                "variance": [float(sum(pick(t)["variance"])) for t in range(8)],
            }
        )
    return {"support": details, "prospective": plans}


def strata(y, arms, p):
    layout = p["layout"]
    effect = (y[:, ::2] != y[:, 1::2]).repeat(2, axis=1)
    groups = {
        "zeroTrust": p["tau"] == 0,
        "zeroSignal": p["q"] == 0,
        "positiveSignal": p["q"] > 0,
        "negativeSignal": p["q"] < 0,
        "disagreeSingle": (p["score"] > 0) != (p["singleScore"] > 0),
        "text": (layout < 16).repeat(2, axis=1),
        "numeric": (layout >= 16).repeat(2, axis=1),
        "effect": effect,
        "noEffect": ~effect,
        "yes": y,
        "no": ~y,
    }
    for t in range(8):
        for i in range(2):
            groups[f"tool{t}input{i}"] = (layout // 2 == t * 2 + i).repeat(2, axis=1)
    return {
        key: {
            "n": int(mask.sum()),
            "hits": {k: int(((a == y) & mask).sum()) for k, a in arms.items()},
        }
        for key, mask in groups.items()
    }


def evaluate(d, p, rows):
    truth, first, other = table(rows, p)
    a = np.asarray(d["bits"])
    if (
        a.shape != (8, len(job.ARMS), 8)
        or a.dtype != np.bool_
        or d["arms"] != list(job.ARMS)
    ):
        raise ValueError("Changed predictions")
    arms = {name: a[:, i] for i, name in enumerate(job.ARMS)}
    m = score(p["layout"], p["recent"], truth, arms, "positive", job.CONTROLS)
    for x in m["arms"].values():
        groups = x["groups"]
        for before, now in (("success", "held0"), ("property", "held1")):
            groups[now] = groups.pop(before)
    recheck = after(p, first, other)
    audit = check(d, rows["pilot"], rows["targets"], [s["held"] for s in c.draw()])
    for key, field in (
        ("hits", "hits"),
        ("both", "both"),
        ("omissions", "omissionHits"),
        ("gains", "candidateGains"),
        ("losses", "candidateLosses"),
    ):
        if audit[key] != {k: v[field] for k, v in m["arms"].items()}:
            raise ArithmeticError("Independent " + key + " check failed")
    if any(v != recheck["hits"][k] for k, v in audit["recheck"].items()):
        raise ArithmeticError("Conditional evaluation changed")
    tools = np.array(m["arms"]["positive"]["scenarioHits"])
    best = max(m["arms"][k]["hits"] for k in job.CONTROLS)
    contrast = {}
    for name in job.CONTROLS:
        ref = m["arms"][name]
        gaps = tools - np.array(ref["scenarioHits"])
        contrast[name] = {
            "wins": int((gaps > 0).sum()),
            "draws": int((gaps == 0).sum()),
            "losses": int((gaps < 0).sum()),
            "gaps": gaps.tolist(),
        }
    oracles = {}
    for name, choices in (
        ("polarity", ("positive", "reverse", "erase")),
        ("mixtures", ("positive", "reverse", "erase", "plus", "minus", "single")),
    ):
        good = np.stack([arms[k] == truth for k in choices])
        oracles[name] = {
            "rowHits": int(good.any(axis=0).sum()),
            "pairHits": int((good[:, :, ::2] & good[:, :, 1::2]).any(axis=0).sum()),
        }
    return {
        "metrics": m,
        "independent": True,
        "topControls": [k for k in job.CONTROLS if m["arms"][k]["hits"] == best],
        "byToolComparison": contrast,
        "recheck": recheck,
        "oracleDiagnostics": oracles,
        "strata": strata(truth, arms, p),
        **progress(rows),
    }


def inputs(folder):
    raw = json.loads((folder / "decisions.json").read_text())
    if c.sha(folder / "questions.npz") != job.QUESTIONS:
        raise ArithmeticError("Panel hash mismatch")
    with np.load(folder / "questions.npz", allow_pickle=False) as f:
        p = dict(f)
    recreated = train.panel(folder)
    if set(p) != set(recreated) or any(
        p[k].tobytes() != v.tobytes() for k, v in recreated.items()
    ):
        raise ArithmeticError("Inputs changed")
    seals = {
        line.split()[1]: line.split()[0]
        for line in (folder / "outputs.sha256").read_text().splitlines()
    }
    if seals["decisions.json"] != c.sha(
        folder / "decisions.json"
    ) or raw != job.decisions(p, {"bits": np.array(raw["bits"])}, seals["pass.json"]):
        raise ValueError("Wrong decision file")
    rows = c.load(folder, "pilot")
    for name, previous in (("pilot", "third"), ("targets", "pilot")):
        x = json.loads((folder / (name + ".json")).read_text())
        if x["metadata"] != {
            "registration": c.REG,
            "stage": name,
            "previous": c.sha(folder / (previous + ".json")),
            "blind": seals["pass.json"],
        }:
            raise ValueError("Broken observation chain")
        rows[name] = x["data"]
        if [(r["t"], r["x"], r["k"]) for r in rows[name]] != c.keys(name, rows, folder):
            raise ValueError("Broken observation order")
    return raw, p, rows


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    print(json.dumps(evaluate(*inputs(folder)), sort_keys=True, allow_nan=False))
