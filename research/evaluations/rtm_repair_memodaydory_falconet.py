"""FALCONET. Reconstruct post-probe forecasts under a common prior."""

import json

import rtm_repair_memodaydory_bowerbird as a
import torch
from rtm_repair_memodaydory_bowerbird import b, g

SEEDS = range(4401701, 4401713)
METHODS = ("free", "shared", "symmetric")


def mapping(pool):
    keys = torch.arange(32)
    bits = (keys[:, None] >> torch.arange(5)) % 2
    flip = bits[:, 0] == 0 if pool else torch.zeros_like(keys, dtype=torch.bool)
    if pool:
        bits[flip] = 1 - bits[flip]
        bits[:, 1:3] = bits[:, 1:3].sort(1).values
        bits[:, 3:] = bits[:, 3:].sort(1).values
    return a.cell(2 * bits - 1), flip


def observations(seed, axis, noise):
    data, ask, ans = a.world(seed, 32768, axis, noise)
    rng = torch.Generator().manual_seed(seed + 100)
    action = torch.randint(4, (len(data.x),), generator=rng)
    return a.cell(data.history), action, ask(action), (ans.source > 0).long()


def tables(observed, method):
    key, action, reply, source = observed
    index, flip = mapping(method == "symmetric")
    # One count per event. Map observed and future replies bijectively.
    src = source ^ flip[key].long()
    ans = reply ^ (flip[key] & (action == 3)).long()
    bucket = index[key]
    joint = (
        torch.bincount((((bucket * 4 + action) * 2 + ans) * 2 + src), minlength=512)
        .reshape(32, 4, 2, 2)
        .double()
        + 1
    )
    total = torch.bincount(2 * bucket + src, minlength=64).reshape(32, 2).double() + 1
    prior = total / total.sum(1, keepdim=True)
    if method == "free":
        joint = joint / joint.sum((2, 3), keepdim=True)
    else:
        joint = (joint / joint.sum(2, keepdim=True)) * prior[:, None, None, :]
    joint[:, 0, 0] = prior
    joint[:, 0, 1] = 0
    prob = joint.sum(3)[index]
    mean = (joint[..., 1] - joint[..., 0])[index] / prob.clamp_min(1e-30)
    mean[flip] *= -1
    prob[flip, 3] = prob[flip, 3].flip(1)
    mean[flip, 3] = mean[flip, 3].flip(1)
    gap = ((prob * mean).sum(2) - mean[:, 0, :1]).abs().max().item()
    if method != "free":
        assert gap <= 1e-12
    assert (prob.sum(2) - 1).abs().max() < 1e-12 and mean.abs().max() <= 1 + 1e-12
    return (prob, mean), gap


def evaluate(net, d, table, train, test):
    data, ask, ans = train
    feat = a.observe(net, data, d, table, ask)[0]
    weights = {k: b.fit(x, ans.y) for k, x in feat.items() if k != "expanded"}
    new, ask, truth = test
    features, scores, actions, routes, error, off, on = a.observe(
        net, new, d, table, ask
    )
    for k, x in features.items():
        scores[k] = b.design(x) @ weights["write" if k == "expanded" else k]
    scores["withdrawn"] = b.design(off) @ weights["write"]
    actions["withdrawn"] = actions["stop"]
    routes["withdrawn"] = routes["stop"]
    assert torch.equal(
        scores["withdrawn"], b.design(features["stop"]) @ weights["write"]
    )
    assert torch.equal(scores["write"], b.design(on) @ weights["write"])
    err = max(error, (scores["write"] - scores["expanded"]).abs().max().item())
    assert err < g.TOL and torch.equal(scores["expanded"] > 0, scores["write"] > 0)
    return {"max_error": err, "arms": a.grade(truth, scores, actions, routes)}


def trial(seed, noise):
    cfg, w, _ = g.fixture(seed, rows=1, length=2)
    net = g.Dory(cfg, w, g.recurrent)
    rng = torch.Generator().manual_seed(seed + 10000)
    axis = torch.randn(8, generator=rng, dtype=g.D)
    axis = axis / axis.norm()
    seed += 300000 + int(noise * 4) * 100000
    obs = observations(seed + 20000, axis, noise)
    train = a.world(seed + 30000, 2048, axis, noise)
    test = a.world(seed + 40000, 1024, axis, noise, paired=True)
    v = (train[0].x.sum(1) * (2 * train[2].y.double() - 1)[:, None]).mean(0)
    d = v / v.norm()
    reports = {}
    for method in METHODS:
        table, gap = tables(obs, method)
        reports[method] = {**evaluate(net, d, table, train, test), "prior_gap": gap}
    return reports


def outcome(reports):
    def arm(method, name="write"):
        return reports[method]["arms"][name]["contrast"]["all"]

    free = arm("free")
    pooled = arm("symmetric")
    result = {
        "net_vs_free": pooled["net"] - free["net"],
        "net_vs_stop": pooled["net"] - arm("symmetric", "stop")["net"],
        "net_vs_unpooled_stop": pooled["net"] - arm("free", "stop")["net"],
        "net_vs_shared": pooled["net"] - arm("shared")["net"],
        "net_vs_raw": pooled["net"] - arm("symmetric", "raw")["net"],
        "cost_saved": free["price"] - pooled["price"],
        "hits_vs_free": pooled["before"] - free["before"],
    }
    result["policy_pass"] = all(
        result[k] > 0
        for k in ("net_vs_free", "net_vs_stop", "net_vs_unpooled_stop", "cost_saved")
    )
    return result


def study():
    summary = {}
    for noise in (0, 0.25):
        trials = [trial(seed, noise) for seed in SEEDS]
        reports = b.combine(trials)
        for method, row in reports.items():
            row["prior_gap"] = max(t[method]["prior_gap"] for t in trials)
            margins = []
            for k, arm in row["arms"].items():
                z = arm["contrast"]["all"]
                gap = z["fixed"] - z["lost"]
                arm["worst_leave_one_out"] = gap - arm["best_delta"]
                if k != "write":
                    margins.extend([gap, arm["worst_leave_one_out"]])
            row["gate"] = min(margins) > 0
        summary[str(noise)] = {
            "methods": reports,
            "contrasts": outcome(reports),
            "by_wiring": [outcome(t) for t in trials],
        }
    return {
        "summary": summary,
        "seeds": list(SEEDS),
        "checks": ["common_prior", "independent_direct", "withdraw_restore"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
