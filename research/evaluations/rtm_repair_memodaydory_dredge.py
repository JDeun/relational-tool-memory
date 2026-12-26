"""DREDGE. Evaluate raw writes and projections without providing a partner to single requests."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import rtm_repair_memodaydory_chock as ch
import rtm_repair_memodaydory_coaster as co
import rtm_repair_memodaydory_gantry as g
import rtm_repair_memodaydory_mooring as m
import rtm_repair_memodaydory_trawl as tr
import torch
from rtm_repair_memodaydory_chock import cw, law, w
from rtm_repair_memodaydory_coaster import require


def brier(p, y):
    return (p - y).square().sum(2)


def other(p, reply):
    """H-optimal joint action. A single altered mode should not shift the other marginal."""
    action = m._terminal(p, "H")[0]
    marginal = torch.stack((p[:, :, 2] + p[:, :, 3], p[:, :, 1] + p[:, :, 3]), 2)
    before = co.bits(co.pick(action, reply))
    x = co.pick(marginal, reply)
    totals = {"edits": 0, "other": 0, "offTie": 0, "drift": 0}
    for j in (0, 1):
        revised = reply ^ (1 + j)
        # Changing 01 affects the second mode. Inspect the first, and conversely.
        shifted = co.bits(co.pick(action, revised))[:, j] != before[:, j]
        a, b = x[:, j], co.pick(marginal, revised)[:, j]
        clear = ((a - 0.5).abs() > m.TOL) & ((b - 0.5).abs() > m.TOL)
        totals["edits"] += len(p)
        totals["other"] += int(shifted.sum())
        totals["offTie"] += int((shifted & clear).sum())
        totals["drift"] += int(((a - b).abs() > 1e-9).sum())
    return totals


def audit(p, target, reply):
    q = g.project(p)
    y = torch.nn.functional.one_hot(target, p.size(2)).double()
    first, second = brier(p, y), brier(q, y)
    delta = brier(p, q)
    slack = (first - second - delta).mean(1)
    require(slack.min() >= -1e-9, "Projection guarantee")
    result = {
        "n": len(p),
        "distance": float(delta.mean(1).sum()),
        "rawCrossed": float(first.mean(1).sum()),
        "projectedCrossed": float(second.mean(1).sum()),
        "rawObserved": float(co.pick(first, reply).sum()),
        "projectedObserved": float(co.pick(second, reply).sum()),
        "worseObserved": int((co.pick(second - first, reply) > 1e-12).sum()),
        "violations": int((slack < -1e-9).sum()),
    }
    if p.shape[1] == 4:
        result["raw"] = other(p, reply)
        result["projected"] = other(q, reply)
        require(
            result["projected"]["offTie"] == result["projected"]["drift"] == 0,
            "Projected cross-talk",
        )
    return result


def inspect(reports, v, truth):
    results = {}
    latent = cw.setting(v.forced)
    branch = cw.setting(truth[v.tools, :, 3])
    for kind, inputs in reports.items():
        items = []
        for i, (paths, forms) in enumerate(inputs):
            if kind == "single":
                index = (forms > 0).long()
                reply = (truth[v.tools, i, 3] > 0).long()
            else:
                index = w.code(forms)
                reply = branch
            y = index.gather(
                2, latent[:, None, None].expand(-1, index.size(1), 1)
            ).squeeze(2)
            items.append({k: audit(p, y, reply) for k, p in paths.items()})
        results[kind] = tr.combine(items)
    return results


def assess(seed, net, c, plain, v, hist, src):
    original = tr.all_paths
    reports = {"single": [], "joint": []}

    def expanded(net, e, mem, weights, forms, kind):
        paths, err = original(net, e, mem, weights, forms, kind)
        baseline, other_err = original(net, e, mem, plain, forms, kind)
        inspected = {}
        for method in g.METHODS:
            old = "plain" + method.capitalize()
            paths[old] = baseline[method]
            for key in (method, old):
                inspected[key] = paths[key]
                paths[key + "Projected"] = g.project(paths[key])
        reports[kind].append((inspected, forms))
        return paths, max(err, other_err)

    with patch.object(ch, "HEADS", g.METHODS), patch.object(tr, "all_paths", expanded):
        row = tr.assess(seed, net, c, v, hist, src)
    require((len(reports["single"]), len(reports["joint"])) == (2, 1), "Scope")
    row["diagnostic"] = inspect(reports, v, src.truth)
    return row


@torch.no_grad()
def report(file):
    trained = json.loads(Path(file).read_text())
    results = {}
    reductions = {}
    for seed in g.SEEDS:
        net = w.fit.network(seed)
        t = trained[str(seed)]
        param = {
            tag: w.fit.load({"theta": t["theta"], "table": t["table"], **t[tag]})
            for tag in g.ARMS
        }
        src = w.fit.source(seed, 1)
        scenes = law.scene(seed, 1, ordinary=True)
        hist = law.evidence(seed, 1)
        panels = {
            k: assess(
                seed,
                net,
                param["penalized"],
                param["plain"],
                scenes[k],
                hist[k][:, :4],
                src,
            )
            for k in law.PANELS
        }
        joint = tr.combine([p["diagnostic"]["joint"] for p in panels.values()])
        results[seed] = panels
        reductions[seed] = {
            k: {"distance": v["distance"] / v["n"], "offTie": v["raw"]["offTie"]}
            for k, v in joint.items()
        }
    rows = [row for by_panel in results.values() for row in by_panel.values()]
    reduced = all(
        a["internal"][k] < a["plainInternal"][k]
        for a in reductions.values()
        for k in ("distance", "offTie")
    )
    return {
        "bySeed": results,
        "total": tr.summarize(rows),
        "diagnostic": tr.combine([row["diagnostic"] for row in rows]),
        "reductions": reductions,
        "improvedEverySeed": reduced,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
