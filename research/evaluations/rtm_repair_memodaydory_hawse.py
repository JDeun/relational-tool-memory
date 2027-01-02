"""HAWSE. Measure planning with identical probes merged, then verify from scratch."""

import fcntl
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_repair_memodaydory_deckbeam as b
import rtm_repair_memodaydory_pelorus as p
import rtm_repair_memodaydory_pennon as n
import torch
from rtm_repair_memodaydory_chock import cache, cw, law, sp, w
from rtm_repair_memodaydory_coaster import difference, require

SEED = p.SEEDS[-1]
MODES = ("full", "cached", "serial", "direct", "bins", "productGate")
SCOPES = ("single", "joint")


def setup(model, scope):
    c = w.fit.load(json.loads(Path(model).read_text())[str(SEED)])
    return w.fit.network(SEED), c, law.g._paths(), p.first(request(scope))


def schedule():
    for i in range(3):
        for j in range(2):
            for k in range(len(MODES)):
                yield i, SCOPES[(j + i) % 2], MODES[(k + 2 * i + j) % len(MODES)]


def request(scope):
    return {"single": (0,), "joint": (0, 1)}[scope]


def dataset(scope):
    scenes = law.scene(SEED, 1, ordinary=True)
    env = p.world(SEED, 1)
    rows = []
    for key in p.PANELS:
        v = scenes[key]
        for rho in (0, 1):
            log, replies = p.observe(env, request(scope), rho)
            rows.append(
                {
                    "x": v.x,
                    "tools": v.tools,
                    "s": log.s,
                    "c": log.c,
                    "rho": torch.tensor([rho]),
                    "signals": replies,
                }
            )
    return rows


def evidence(data):
    return p.Log(data["s"], data["c"], int(data["rho"].item()))


def reduce(log):
    pi, prob = p.filter_log(log)
    if log.rho == 0:
        # All probes have the same conditional experiment. Keep the first in tie order.
        return pi[:, :3], prob[:, :3]
    return pi, prob


def predict(setup, data, scope, mode, pi):
    net, c, paths, table = setup
    x = data["x"]
    read = law.g._read(x[:, :19].contiguous(), c["theta"].expand(len(x), -1), paths)
    if mode != "direct":
        bins = law.mix(
            c["table"].expand(len(x), -1, -1, -1), read.hard_logits, x.new_zeros(len(x))
        )
    q = bins if mode == "bins" else cw.probabilities(read.logits)
    nrows, k = len(x), pi.shape[1]
    ids = data["tools"]
    if mode in ("bins", "direct"):
        return p.collapse(
            q.repeat_interleave(k, dim=0), pi[ids].flatten(0, 1), table
        ).view(nrows, k, -1)
    r = torch.cat([q, bins - q], 1)
    name = scope + ("productGate" if mode == "productGate" else "internal")
    theta = c[name]
    code = pi.flatten(0, 1)
    if scope == "single":
        code = torch.cat(
            [code, table.expand(len(code), -1), code.new_zeros(len(code), 1)], 1
        )
    z = sp.slot(code, theta).view(len(pi), k, 8)
    if mode != "productGate":
        cue = w.fit.cues(read)
        if mode != "full":
            mem = w.fit.ff.stream(net, cue)

    def tile(i, j):
        width = j - i
        s = z[ids, i:j].flatten(0, 1)
        base = p.collapse(
            q.repeat_interleave(width, dim=0), pi[ids, i:j].flatten(0, 1), table
        )
        v = r.repeat_interleave(width, dim=0)
        if mode == "full":
            seq = torch.cat(
                [cue.repeat_interleave(width, dim=0), s[:, None], v[:, None]], 1
            )
            extra = net.layer(seq, 0)[:, -1] - v
        elif mode == "productGate":
            extra = s.tanh() * v
        else:
            prev = (
                mem
                if width == 1
                else cache.Cache(*(a.repeat_interleave(width, dim=0) for a in mem))
            )
            extra = sp.differentiable(net, p.ch.advance(net, prev, s), v) - v
        resp = p.ch.response(base, v, extra, theta)
        return torch.lerp(base, resp, c[name + "Alpha"]).view(nrows, width, -1)

    if mode == "serial":
        return torch.cat([tile(i, i + 1) for i in range(k)], 1)
    return tile(0, k)


def apply(policy, data):
    reply = data["signals"][data["tools"]]
    return torch.stack([policy.pick, n.select(policy, reply)])


def cycle(fit, data, scope, mode, log=None):
    start = perf_counter_ns()
    pi, prob = reduce(evidence(data))
    update = perf_counter_ns()
    y = predict(fit, data, scope, mode, pi)
    policy = n.plan(
        y, prob[data["tools"]], "single" if scope == "single" else "balanced"
    )
    ready = perf_counter_ns()
    out = apply(policy, data)
    done = perf_counter_ns()
    if log is not None:
        log.append([update - start, ready - update, done - ready])
    return out


def job(model, file, scope, mode):
    fit = setup(model, scope)
    rows = b.unpack(file)
    model_sum = b.sha(model)
    input_sum = b.digest(b.pack(rows))
    require(rows[0]["s"].size(2) == len(request(scope)), "Scope")
    pre = b.peak()
    out = torch.empty(b.WARM + b.COUNT, 2, 128, dtype=torch.long)
    for i in range(b.WARM):
        out[i] = cycle(fit, rows[i], scope, mode)
    ready = b.peak()
    times, log = [], []
    start = perf_counter_ns()
    for i in range(b.COUNT):
        t = perf_counter_ns()
        out[b.WARM + i] = cycle(fit, rows[i % 4], scope, mode, log)
        times.append(perf_counter_ns() - t)
    elapsed = perf_counter_ns() - start
    end = b.peak()
    return {
        **b.metrics(elapsed, times, [pre, ready, end]),
        "model": model_sum,
        "input": input_sum,
        "decisions": b.decisions_hash(out),
        "parts": log,
    }


def measure(model):
    require(sys.platform == "darwin", "Expected ru_maxrss in bytes")
    jobs = []
    with Path(model).open("rb") as handle, tempfile.TemporaryDirectory() as work:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for scope in SCOPES:
            np.savez(Path(work) / (scope + ".npz"), **b.pack(dataset(scope)))
        for rep, scope, mode in schedule():
            raw = subprocess.check_output(
                [
                    sys.executable,
                    __file__,
                    "job",
                    model,
                    str(Path(work) / (scope + ".npz")),
                    scope,
                    mode,
                ]
            )
            jobs.append({"round": rep, "scope": scope, "mode": mode, **json.loads(raw)})
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "macOS": platform.mac_ver()[0],
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "warm": b.WARM,
        "batches": b.COUNT,
        "runs": jobs,
    }


def replay(model, scope):
    fit = setup(model, scope)
    net, c, _, table = fit
    rows = dataset(scope)
    digest = b.digest(b.pack(rows))
    env = p.world(SEED, 1)
    scenes = law.scene(SEED, 1, ordinary=True)
    answers = {k: [] for k in MODES}
    panels = []
    error = 0.0
    objective = "single" if scope == "single" else "balanced"
    for i, data in enumerate(rows):
        e = p.inputs(net, data["x"], c)
        mem = w.fit.ff.stream(net, e.cue)
        tools = data["tools"]
        log = evidence(data)
        laws, err = n.paths(net, c, e, mem, tools, log, table, scope)
        error = max(error, err)
        pi, prob = reduce(log)
        target = p.target(env, scenes[p.PANELS[i // 2]], request(scope))
        stats = {}
        for key in MODES:
            ref = key if key in laws else "internal"
            y0, pr = laws[ref]
            main = n.plan(y0, pr, objective)
            out = apply(main, data)
            y = predict(fit, data, scope, key, pi)
            a = n.plan(y, prob[tools], objective)
            full = y
            if log.rho == 0:
                full = torch.cat(
                    [y[:, :1], y[:, 1:].repeat(1, len(request(scope)) + 1, 1)], 1
                )
            error = max(error, difference(full, y0))
            require(
                torch.equal(a.action, main.action[:, : y.size(1)]), "Conditional choice"
            )
            require(torch.equal(apply(a, data), out), "Probe or action mismatch")
            correct = n.correct(out[1], target, objective)
            stats[key] = n.score(correct, out[0], objective)
            answers[key].append(out)
        panels.append(stats)
    totals = {k: n.co.add([row[k] for row in panels]) for k in MODES}
    hashes = {
        k: b.decisions_hash(torch.stack(seq[: b.WARM] + seq * (b.COUNT // 4)))
        for k, seq in answers.items()
    }
    return {
        "totals": totals,
        "panels": panels,
        "hashes": hashes,
        "input": digest,
        "maxError": error,
    }


def check(model, file):
    raw = json.loads(Path(file).read_text())
    require(
        (raw["system"], raw["warm"], raw["batches"], raw["threads"])
        == ("Darwin", 2, 24, 1),
        "Environment",
    )
    ref = {s: replay(model, s) for s in SCOPES}
    digest = b.sha(model)
    items = []
    for (rep, s, k), row in zip(schedule(), raw["runs"], strict=True):
        require((row["round"], row["scope"], row["mode"]) == (rep, s, k), "Order")
        require(
            (row["model"], row["input"], row["decisions"])
            == (digest, ref[s]["input"], ref[s]["hashes"][k]),
            "Hash",
        )
        metrics = b.metrics(row["totalNs"], row["batchesNs"], row["rssBytes"])
        require(all(row[i] == v for i, v in metrics.items()), "Metric")
        for times, elapsed in zip(row["parts"], row["batchesNs"], strict=True):
            require(min(times) > 0 and sum(times) <= elapsed, "Intervals")
        update, planning, reading = map(sum, zip(*row["parts"], strict=True))
        totals = ref[s]["totals"][k]
        items.append(
            {
                "round": rep,
                "scope": s,
                "mode": k,
                "updateNs": update,
                "planNs": planning,
                "applyNs": reading,
                "perCorrectNs": row["totalNs"] / (6 * totals["hits"]),
                "perCompleteNs": row["totalNs"] / (6 * totals["pairs"]),
                **{
                    x: row[x]
                    for x in ("totalNs", "medianNs", "p95Ns", "peakBytes", "addedBytes")
                },
            }
        )
    return {
        "sealed": b.sha(file),
        "verified": len(items),
        "timing": items,
        "reference": ref,
        "tokensPerBatch": 128 * 19,
        "scheduledRows": 128 * b.COUNT,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        result = {"measure": measure, "job": job, "check": check}[sys.argv[1]](
            *sys.argv[2:]
        )
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
