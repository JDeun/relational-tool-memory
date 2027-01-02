"""LEEBOARD. Preserve soft marginals and transport the learned odds ratio."""

import rtm_repair_memodaydory_cutwater as cw
import rtm_repair_memodaydory_jackstay as j
import rtm_repair_memodaydory_jackstay_law as law
import torch

SEEDS = range(1503101, 1503109)


def transport(estimate):
    """On the feasible interval the two products vary in opposite directions."""
    bins = estimate.joint
    if not (bins.isfinite().all() and (bins > 0).all()):
        raise ValueError("Training cell counts must be smoothed")
    a, b, c, d = bins.unbind(1)
    p, q = estimate.soft.sigmoid().unbind(1)
    lo, hi = (p + q - 1).clamp_min(0), torch.minimum(p, q)
    for _ in range(64):
        t = (lo + hi) / 2
        lower = t * (1 - p - q + t) * b * c < (p - t) * (q - t) * a * d
        lo, hi = torch.where(lower, t, lo), torch.where(lower, hi, t)
    t = (lo + hi) / 2
    joint = torch.stack((1 - p - q + t, q - t, p - t, t), 1).clamp_min(0)
    product = cw.probabilities(estimate.soft)
    x, y, z, w = joint.unbind(1)
    if not (
        joint.isfinite().all()
        and (joint.sum(1) - 1).abs().max() <= 1e-12
        and (law.independent(joint) - product).abs().max() <= 1e-12
        and (x * w * b * c - y * z * a * d).abs().max() <= 1e-12
    ):
        raise ArithmeticError("Marginal or cross-product mismatch")
    return estimate._replace(joint=joint, product=product)


def endpoints(net, triangle, scene, e, estimate, w):
    initial, final = (
        j.predict(net, triangle, scene.x, estimate, cw.infer(h)[scene.tools], w)
        for h in (e.original, e.measured)
    )
    moved = j.replay(net, scene, e, estimate.joint, w["internal"], initial[0], final[0])
    return initial, final, moved


def merge(current, prior):
    state, pred, err = current
    _, earlier, gap = prior
    if pred.keys() != earlier.keys():
        raise ArithmeticError("Both designs require the same controls")
    return state, {**pred, **{"bin_" + k: v for k, v in earlier.items()}}, max(err, gap)


def paired(a, b, truth):
    left = (a > 0) == (truth > 0)
    right = (b > 0) == (truth > 0)
    return {
        "answers": j.contrast(left, right),
        "pairs": j.contrast(left.all(1), right.all(1)),
    }


def trial(seed):
    cfg, w, _ = cw.fixture(seed)
    net, triangle = cw.Dory(cfg, w, cw.recurrent), cw.Dory(cfg, w, cw.parallel)
    train, v = law.scene(seed, 0), law.scene(seed, 1)
    bins = law.fit(train, v)
    updated = {k: transport(z) for k, z in bins.items()}
    heads = [j.heads(net, train, x) for x in (bins, updated)]
    saved = {}
    for p in law.PANELS:
        e = cw.evidence(v[p])
        n = len(train[p].x)
        before, after = (
            law.Estimate(*(x[n:] for x in track[p])) for track in (bins, updated)
        )
        old, new = (
            endpoints(net, triangle, v[p], e, z, read)
            for z, read in zip((before, after), heads, strict=True)
        )
        saved[p] = (e, before, after, old, new)
    # All interventions and restorations are complete for both designs.
    panels, masks = {}, {}
    for p in law.PANELS:
        e, before, after, old, new = saved[p]
        scene = v[p]
        initial = merge(new[0], old[0])
        final = merge(new[1], old[1])
        row, masks[p] = j.compare(scene, after, e, initial, final, new[2])
        row["binReplay"] = old[2]
        row["binCalibration"] = j.calibration(before, scene.forced)
        target = cw.target(scene.forced, e.truth[scene.tools])
        row["versusBin"] = {
            stage: {k: paired(old[i][1][k], z, target) for k, z in new[i][1].items()}
            for i, stage in enumerate(("initial", "final"))
        }
        panels[p] = row
    crossings = {}
    for a, b in (
        ("shortIndependent", "longIndependent"),
        ("shortShared", "longShared"),
        ("shortIndependent", "shortShared"),
        ("longIndependent", "longShared"),
    ):
        if not (
            torch.equal(v[a].forced, v[b].forced)
            and torch.equal(saved[a][0].truth, saved[b][0].truth)
        ):
            raise ArithmeticError("Unmatched panels")
        crossings[a + "To" + b] = {
            k: {
                "answers": j.contrast(left, masks[b][k]),
                "pairs": j.contrast(left.all(1), masks[b][k].all(1)),
            }
            for k, left in masks[a].items()
        }
    return {"panels": panels, "crossings": crossings}


def pool(rows):
    out = j.pool(rows)
    for r in rows:
        cw.ss.add_counts(out.setdefault("versusBin", {}), r["versusBin"])
        for changes in r["binReplay"].values():
            cw.ss.add_counts(out.setdefault("binMoved", {}), changes)
    out["binBrier11"] = {
        k: sum(r["binCalibration"][k] for r in rows) / out["errors"]["n"]
        for k in ("joint", "product")
    }
    metrics = out["measures"]
    for name, delta in out["versusBin"]["final"].items():
        for level, key in (("answers", "hits"), ("pairs", "pairs")):
            change = delta[level]
            if (
                metrics[name][key] - metrics["bin_" + name][key]
                != change["fixed"] - change["lost"]
            ):
                raise ArithmeticError("Unmatched evidence")
    if metrics["product"] != metrics["softLogit"]:
        raise ArithmeticError("Changed marginal control")
    out["oddsPass"] = out["jointPass"] and all(
        metrics["joint"][k] > metrics["product"][k] for k in ("hits", "pairs")
    )
    out["continuousPass"] = all(
        metrics["internal"][k] > metrics["bin_internal"][k] for k in ("hits", "pairs")
    )
    return out


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    details = {str(seed): trial(seed) for seed in SEEDS}
    panels = {
        p: pool([row["panels"][p] for row in details.values()]) for p in law.PANELS
    }
    crossings = {}
    for row in details.values():
        cw.ss.add_counts(crossings, row["crossings"])
    return {
        "panels": panels,
        "crossings": crossings,
        "seeds": details,
        "oddsPassShared": all(
            v["oddsPass"] for k, v in panels.items() if k.endswith("Shared")
        ),
        "strictPass": all(p["strictPass"] for p in panels.values()),
        "otherControlsPass": all(p["otherControlsPass"] for p in panels.values()),
    }


if __name__ == "__main__":
    print(cw.ss.display(report()))
