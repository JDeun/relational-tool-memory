"""SIGHTLINE. Test learning opportunity costs when a second check may be denied."""

import json
import sys
from fractions import Fraction

import rtm_repair_memodaydory_azimuth as az
import rtm_repair_memodaydory_transit as t
import torch
from rtm_repair_memodaydory_caravel import FIELDS, breakdown, hits, label, record
from rtm_repair_memodaydory_transit import a, g, require

s, k = az.s, az.k
PRIMARY = "regret.center.matrix"


def unpack(row):
    return {
        task: {key: torch.tensor(x, dtype=g.DT) for key, x in weights.items()}
        for task, weights in row.items()
    }


def estimates(net, history, params):
    freq, mem, cal = a.prepare(net, history)
    inputs = (net, mem, cal, freq)
    out = {
        "population": t.gains(k.posterior(freq)),
        "zero": t.gains(freq.new_zeros(len(freq))),
    }
    for key in az.KEYS:
        out["scalar." + key] = az.scalar(*inputs, params["scalar"][key], key)
        for name in ("regression", "regret"):
            scores = az.contrasts(*inputs, params[name][key], key) / 16
            out[name + "." + key] = scores
            out[name + ".center." + key] = t.center(scores)
    for key in ("exact", "remove", "reverse", "noFeedback", "literal"):
        scores = az.contrasts(*inputs, params["regret"]["matrix"], key) / 16
        out[key] = t.center(scores)
    error = {
        key: float((out[PRIMARY] - out[key]).abs().max())
        for key in ("exact", "literal")
    }
    require(max(error.values()) < 1e-9, "read discrepancy")
    return out, error


def answers(trace, truth, kind):
    target = label(truth, kind)

    def score(ans):
        return hits(ans, target) if kind == "joint" else (ans == target)[:, None]

    return trace, score(torch.zeros_like(target)), score(trace[:, 0])


def snapshot(net, log, theta):
    freq, mem, cal = a.prepare(net, log)
    out = az.read(net, mem, cal, theta, "matrix")
    state = mem.previous.state + s.materialize(
        s.factors(torch.cat((mem.x, cal), 1), theta, "matrix")
    )
    query = s.next_query(net, mem, s.position(net, out.route))
    return {
        "counts": freq,
        "context": cal,
        "prefix": mem.previous.state,
        "state": state,
        "first": out.first,
        "route": out.route[:, None],
        "direction": query.direction,
        "second": out.second,
        "scores": t.center(az.decode(out, theta) / 16),
    }


def audit(net, log, theta, cases, u):
    picks = a.pairs(log)
    valid = picks[0]
    levels = [log]
    for _ in range(3):
        levels.append(a.exchange(levels[-1], picks))
    states = [snapshot(net, x, theta) for x in levels]

    def compare(x, y, undo, redo, mask):
        require(x.equal(undo) and y.equal(redo), "undo")
        require(x[~mask].equal(y[~mask]), "collateral")
        return int((x != y).reshape(len(x), -1).any(1).sum())

    change = {key: compare(*(s[key] for s in states), valid) for key in states[0]}
    require(
        change["context"] == change["prefix"] == 0
        and change["counts"] == int(valid.sum()),
        "association",
    )
    for key in t.Q:
        q = float(Fraction(key))
        for kind in t.KINDS:
            events = [
                t.trace(
                    t.choose(state["scores"], q, kind)[cases.index],
                    cases.probes,
                    u < q,
                    kind,
                )
                for state in states
            ]
            change[key + kind] = [
                compare(*(e[:, part] for e in events), valid[cases.index])
                for part in (slice(1, None), 0)
            ]
    return change


def report(seed, params):
    net = g.network(seed)
    sigma, log = k.data(seed, False)
    estimates_by_name, error = estimates(net, log, params)
    belief = k.posterior(k.counts(log))
    cases = a.targets(sigma, seed)
    u = torch.rand(
        len(cases.index),
        generator=torch.Generator().manual_seed(seed * 100 + 23),
        dtype=g.DT,
    )
    effects = audit(net, log, params["regret"]["matrix"], cases, u)
    groups = 2 * (sigma[cases.index].long() + 1) + cases.cell
    data = {}
    for key in t.Q:
        q = float(Fraction(key))
        data[key] = {}
        for kind in t.KINDS:
            decisions = {
                m: t.choose(value, q, kind) for m, value in estimates_by_name.items()
            }
            paths = {
                m: t.trace(code[cases.index], cases.probes, u < q, kind)
                for m, code in decisions.items()
            }
            for ref in ("literal", "exact"):
                require(
                    decisions[ref].equal(decisions[PRIMARY])
                    and paths[ref].equal(paths[PRIMARY]),
                    "projected policy",
                )
            scores = {m: answers(path, cases.target, kind) for m, path in paths.items()}
            summary = {}
            for name, code in decisions.items():
                # Controls are the first argument. Positive wins favor that row.
                obs = record(scores[name], scores[PRIMARY])
                ev = t.expect(code, belief, q, kind)
                regret = (
                    t.expect(decisions["population"], belief, q, kind)[:, -1]
                    - ev[:, -1]
                )
                require(float(regret.min()) >= -1e-12, "upper bound")
                summary[name] = {
                    "actual": obs.sum(0).tolist(),
                    "expected": ev.mean(0).tolist(),
                    "latent": t.expect(code, sigma, q, kind).mean(0).tolist(),
                    "regret": float(regret.mean()),
                    "different": int((code != decisions["population"]).sum()),
                }
                if key == "1/2":
                    summary[name]["groups"] = breakdown(obs, groups)
            data[key][kind] = summary
    return {"error": error, "edits": effects, "scores": data}


@torch.inference_mode()
def study(model):
    with open(model) as fp:
        fit = json.load(fp)
    return {
        "seeds": {i: report(i, unpack(fit[str(i)])) for i in az.SEEDS},
        "fields": FIELDS,
        "primary": PRIMARY,
        "value": ["H", "J", "checks", "net"],
        "groups": "2*(sigma+1)+H",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
