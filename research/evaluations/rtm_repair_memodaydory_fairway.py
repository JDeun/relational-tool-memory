"""FAIRWAY. Sealed CPU timings of independent, contingent setting-11 probes."""

import fcntl
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_repair_memodaydory_coaster as co
import rtm_repair_memodaydory_deckbeam as b
import rtm_repair_memodaydory_deckread as dr
import rtm_repair_memodaydory_mooring as m
import rtm_repair_memodaydory_windrose as w
import torch
from rtm_repair_memodaydory_deckbeam import require
from rtm_repair_memodaydory_deckread import cache, cw, law, sp

SEED = w.SEEDS[-1]
MODES = ("repeat", "stream", "exact", "blind", "cueDirect", "transport", "product")
SCOPES = ("both", "adaptive")


def settings(file):
    c = w.fit.load(json.loads(Path(file).read_text())[str(SEED)])
    return w.fit.network(SEED), c, law.g._paths()


def generate():
    scenes = law.scene(SEED, 1, ordinary=True)
    hist = law.evidence(SEED, 1)
    events = b.pairs(w.fit.source(SEED, 1))
    return [
        {
            "x": scenes[k].x,
            "tools": scenes[k].tools,
            "history": hist[k][:, :4].contiguous(),
            **events,
        }
        for k in law.PANELS
    ]


def schedule():
    for i in range(3):
        for j in range(2):
            for a in range(7):
                yield i, SCOPES[(i + j) % 2], MODES[(a + 2 * i + j) % 7]


def probe(events, flip, tools, rows, mode):
    # A fresh block of pairs for each requested (row, mode), even when tools repeat.
    ids = tools[rows]
    y = events[ids, mode, 3]
    bit = (y[:, :, 0] ^ y[:, :, 1] ^ flip[ids, mode, None]).sum(1) > y.shape[1] // 2
    return bit.long() << (1 - mode)


def follow(plan, tools, ask):
    # Look up only branches made available by probes already paid for.
    current = torch.zeros_like(tools)
    i = (plan.root != 0).nonzero().flatten()
    which = plan.root[i] - 1
    current[i] = ask(i, which)
    more = plan.mask[i, current[i]] == 3
    j = i[more]
    current[j] |= ask(j, 1 - which[more])
    return torch.stack(
        (co.pick(plan.action, current), co.pick(plan.mask, current), plan.root), 1
    )


def table_for_confirmed(first, tools, ask):
    rows = torch.arange(len(tools)).repeat_interleave(2)
    modes = torch.arange(2).repeat(len(tools))
    reply = ask(rows, modes).reshape(-1, 2).sum(1)
    value = 2 * co.bits(reply).double() - 1
    return torch.cat((first[tools], value[:, :, None]), 2)[:, None]


def predict(net, c, paths, data, tables, mode):
    x = data["x"][:, :19].contiguous()
    v = law.g._read(x, c["theta"].expand(len(x), -1), paths)
    weight = law.posterior(data["history"])[data["tools"]]
    bins = law.mix(c["table"].expand(len(x), -1, -1, -1), v.hard_logits, weight)
    mass = dr.transport(v.logits, bins)
    copies = tables.shape[1]
    t = tables.flatten(0, 1)
    if mode in ("transport", "product"):
        q = mass if mode == "transport" else law.law.independent(mass)
        q = q.repeat_interleave(copies, 0) if copies > 1 else q
    else:
        cue = w.fit.cues(v)
        key = mode if mode in ("blind", "cueDirect") else "internal"
        theta = c[key]
        n = 1 if mode == "blind" else copies
        p = mass if n == 1 else w.repeat(mass)
        code = torch.zeros_like(p) if mode == "blind" else (2 * t[:, 0] + t[:, 1]) / 3
        z = sp.slot(w.raw(p, code), theta)
        if mode == "cueDirect":
            avg = cue.mean(1)
            extra = torch.tanh(z + (avg if n == 1 else w.repeat(avg)))
        elif mode == "repeat":
            prefix = cue if n == 1 else w.repeat(cue)
            extra = net.layer(torch.cat((prefix, z[:, None]), 1), 0)[:, -1] - z
        else:
            prefix = (cache.prepare if mode == "exact" else w.fit.ff.stream)(net, cue)
            if n > 1:
                prefix = cache.Cache(*(w.repeat(r) for r in prefix))
            extra = cache.finish(net, prefix, z) - z
        q = torch.lerp(p, w.latent(p, z, extra, theta), c[key + "Alpha"])
        if n < copies:
            q = w.repeat(q)
    return w.push(q, w.code(t)).view(-1, copies, 4)


def answer(net, c, paths, data, scope, mode, trace=None):
    tools = data["tools"]
    flip = dr.orientation(data["refs"])
    events = data["events"]
    first = dr.observe(events[:, :, :3], flip)[:, :, :3]

    def ask(rows, which):
        if trace is not None:
            trace["asks"].append((rows.clone(), which.clone()))
        return probe(events, flip, tools, rows, which)

    if scope == "both":
        t = table_for_confirmed(first, tools, ask)
    else:
        t = w.hypotheses(first)[tools]
    dist = predict(net, c, paths, data, t, mode)
    if trace is not None:
        trace.update(t=t, dist=dist)
    if scope == "both":
        a = m._terminal(dist[:, 0], "balanced")[0]
        return torch.stack((a, torch.full_like(a, 3), torch.ones_like(a)), 1)
    return follow(m.plans(dist, "balanced")["adaptive"], tools, ask)


def job(model, file, scope, mode):
    net, c, paths = settings(model)
    rows = b.unpack(file)
    model_sum = b.sha(model)
    input_sum = b.digest(b.pack(rows))
    pre = b.peak()
    out = torch.empty(b.WARM + b.COUNT, 128, 3, dtype=torch.long)
    for i in range(b.WARM):
        out[i] = answer(net, c, paths, rows[i], scope, mode)
    ready = b.peak()
    times = []
    start = perf_counter_ns()
    for i in range(b.COUNT):
        begin = perf_counter_ns()
        out[b.WARM + i] = answer(net, c, paths, rows[i % 4], scope, mode)
        times.append(perf_counter_ns() - begin)
    elapsed = perf_counter_ns() - start
    end = b.peak()
    return {
        **b.metrics(elapsed, times, [pre, ready, end]),
        "model": model_sum,
        "input": input_sum,
        "decisions": b.decisions_hash(out),
    }


def measure(model):
    require(sys.platform == "darwin", "Expected ru_maxrss in bytes")
    jobs = []
    with Path(model).open("rb") as handle, tempfile.TemporaryDirectory() as work:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = Path(work) / "held.npz"
        np.savez(file, **b.pack(generate()))
        for rep, scope, mode in schedule():
            raw = subprocess.check_output(
                [sys.executable, __file__, "job", model, str(file), scope, mode]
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


def verify(model):
    net, c, paths = settings(model)
    scenes = law.scene(SEED, 1, ordinary=True)
    live = generate()
    inputs = b.digest(b.pack(live))
    src = w.fit.source(SEED, 1)
    all_tables = w.hypotheses(w.first_three(src.original))
    table = cw.infer(src.measured)
    require(torch.equal(table, src.truth), "True relation")
    seq = {(s, k): [] for s in SCOPES for k in MODES}
    panels = {}
    error = 0.0
    for panel, data in zip(law.PANELS, live, strict=True):
        v = scenes[panel]
        tools = v.tools
        reply = cw.setting(table[:, :, 3])[tools]
        e = w.evidence(v.x, tools, data["history"], all_tables, c)
        _, dist, _, err = co.distributions(net, e, c)
        error = max(error, err)
        truth = cw.target(v.forced, src.truth[tools]) > 0
        panels[panel] = {s: {} for s in SCOPES}
        for (scope, mode), log in seq.items():
            trace = {"asks": []}
            out = answer(net, c, paths, data, scope, mode, trace)
            log.append(out)
            key = "internal" if mode in ("repeat", "stream", "exact") else mode
            expected = dist[key]
            ref = m.plans(expected, "balanced")[scope]
            target = torch.stack(
                (co.pick(ref.action, reply), co.pick(ref.mask, reply), ref.root), 1
            )
            require(torch.equal(out, target), "Decision, order or probe mismatch")
            if scope == "both":
                expected = co.pick(expected, reply)[:, None]
                require(torch.equal(trace["t"][:, 0], table[tools]), "Table")
            else:
                require(torch.equal(trace["t"], all_tables[tools]), "Possible tables")
            error = max(error, co.difference(trace["dist"], expected))
            ids = torch.cat([2 * i + j for i, j in trace["asks"]])
            counts = torch.bincount(ids, minlength=len(tools) * 2).reshape(-1, 2)
            require(torch.equal(counts, co.bits(out[:, 1]).long()), "Charge mismatch")
            if scope == "adaptive":
                a, z = trace["asks"][0]
                require(torch.equal(z + 1, out[a, 2]), "First probe")
            correct = co.bits(out[:, 0]) == truth
            panels[panel][scope][mode] = co.score(correct, counts.sum(1), "balanced")
    hashes = {
        k: b.decisions_hash(torch.stack(log[: b.WARM] + log * (b.COUNT // 4)))
        for k, log in seq.items()
    }
    return inputs, hashes, panels, error


def check(model, file):
    raw = json.loads(Path(file).read_text())
    require(
        (raw["system"], raw["warm"], raw["threads"], raw["batches"])
        == ("Darwin", 2, 1, 24),
        "Runtime",
    )
    inputs, hashes, panels, error = verify(model)
    summary = {
        s: {k: co.add([a[s][k] for a in panels.values()]) for k in MODES}
        for s in SCOPES
    }
    timing = []
    key = b.sha(model)
    for (rep, s, k), row in zip(schedule(), raw["runs"], strict=True):
        require((row["round"], row["scope"], row["mode"]) == (rep, s, k), "Schedule")
        require(
            (row["model"], row["input"], row["decisions"])
            == (key, inputs, hashes[s, k]),
            "Hashes",
        )
        metrics = b.metrics(row["totalNs"], row["batchesNs"], row["rssBytes"])
        require(all(row[x] == v for x, v in metrics.items()), "Measurement summary")
        answers = summary[s][k]
        timing.append(
            {
                "round": rep,
                "scope": s,
                "mode": k,
                "individualNs": row["totalNs"] / (6 * answers["hits"]),
                "pairNs": row["totalNs"] / (6 * answers["pairs"]),
                **{
                    j: row[j]
                    for j in ("totalNs", "medianNs", "p95Ns", "peakBytes", "addedBytes")
                },
            }
        )
    lookup = {(r["round"], r["scope"], r["mode"]): r for r in timing}

    def wins(scope, other):
        return {
            k: sum(
                lookup[i, scope, "stream"][k] < lookup[i, scope, other][k]
                for i in range(3)
            )
            for k in (
                "totalNs",
                "medianNs",
                "p95Ns",
                "peakBytes",
                "addedBytes",
                "individualNs",
                "pairNs",
            )
        }

    comparison = {s: {k: wins(s, k) for k in MODES if k != "stream"} for s in SCOPES}
    passed = all(
        comparison["adaptive"]["repeat"][k] == 3
        for k in ("totalNs", "peakBytes", "addedBytes")
    )
    return {
        "sealed": b.sha(file),
        "maxError": error,
        "total": summary,
        "panels": panels,
        "vs": comparison,
        "fasterAndSmaller": passed,
        "verified": len(timing),
        "timing": timing,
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
