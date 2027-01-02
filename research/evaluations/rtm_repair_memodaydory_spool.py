"""SPOOL. Seal process costs before scoring first and corrected requests."""

import fcntl
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_repair_memodaydory_chock as ch
import rtm_repair_memodaydory_coaster as co
import rtm_repair_memodaydory_deckbeam as b
import rtm_repair_memodaydory_deckread as dr
import rtm_repair_memodaydory_mooring as m
import rtm_repair_memodaydory_trawl as tr
import torch
from rtm_repair_memodaydory_chock import cache, cw, law, sp, w
from rtm_repair_memodaydory_deckbeam import require

SEED = ch.SEEDS[-1]
MODES = ("rebuild", "cached", "exact", "shift", "sum", "productGate", "output")
SCOPES = ("single", "joint")


def setup(model):
    c = w.fit.load(json.loads(Path(model).read_text())[str(SEED)])
    return w.fit.network(SEED), c, law.g._paths()


def schedule():
    for i in range(3):
        for j in range(2):
            for k in range(len(MODES)):
                yield i, SCOPES[(j + i) % 2], MODES[(k + j + 2 * i) % len(MODES)]


def dataset(scope):
    scenes = law.scene(SEED, 1, ordinary=True)
    hist = law.evidence(SEED, 1)
    initial = b.pairs(w.fit.source(SEED, 1))
    change = b.pairs(w.fit.source(SEED, 1, change=(False, True)))
    require(torch.equal(initial["refs"], change["refs"]), "Probe polarity")
    require(
        torch.equal(initial["events"][:, :, :3], change["events"][:, :, :3]),
        "Logged history",
    )
    require(torch.equal(initial["events"][:, 0], change["events"][:, 0]), "Partner")
    start = 1 if scope == "single" else 0
    return [
        {
            "x": scenes[k].x,
            "tools": scenes[k].tools,
            "history": hist[k][:, :4].contiguous(),
            "refs": initial["refs"][:, start:].contiguous(),
            "events": initial["events"][:, start:].contiguous(),
            "update": change["events"][:, -1:, 3:].contiguous(),
        }
        for k in law.PANELS
    ]


def features(net, c, paths, data, mode):
    x = data["x"]
    read = law.g._read(x[:, :19].contiguous(), c["theta"].expand(len(x), -1), paths)
    weight = law.posterior(data["history"])[data["tools"]]
    bins = law.mix(c["table"].expand(len(x), -1, -1, -1), read.hard_logits, weight)
    p = dr.transport(read.logits, bins)
    state = {"q": p}
    if mode == "shift":
        return state
    channel = w.channel(read.hard_logits, weight)
    state["r"] = torch.cat((bins - p, channel - p), 1)
    if mode == "output":
        state["clean"] = net.layer(x, 0)[:, -1].clone()
    if mode in ("cached", "exact", "rebuild"):
        cue = w.fit.cues(read)
        if mode == "rebuild":
            state["cue"] = cue
        else:
            prefix = (cache.prepare if mode == "exact" else w.fit.ff.stream)(net, cue)
            state.update(tail=prefix.tail, state=prefix.state)
    return state


def encode(t):
    if t.size(1) == 1:
        return (t[:, 0] > 0).long(), t[:, 0], 2
    return w.code(t), (2 * t[:, 0] + t[:, 1]) / 3, 4


def score(net, c, scope, mode, state, t):
    index, code, n = encode(t)
    p = state["q"]
    base = ch.project(p, index, n)
    if mode == "shift":
        return base
    key = scope + ("internal" if mode in ("rebuild", "cached", "exact") else mode)
    theta = c[key]
    z = sp.slot(torch.cat((p, code), 1), theta)
    r = state["r"]
    if mode == "rebuild":
        sequence = torch.cat((state["cue"], z[:, None], r[:, None]), 1)
        extra = net.layer(sequence, 0)[:, -1] - r
    elif mode in ("cached", "exact"):
        prev = cache.Cache(state["tail"], state["state"])
        extra = cache.finish(net, ch.advance(net, prev, z), r) - r
    elif mode == "sum":
        extra = (z + r).tanh()
    elif mode == "productGate":
        extra = z.tanh() * r
    elif mode == "output":
        extra = z * state["clean"]
    else:
        raise ValueError(mode)
    return torch.lerp(base, ch.response(base, r, extra, theta), c[key + "Alpha"])


def action(p):
    if p.shape[1] == 2:
        return (p[:, 1] > 0.5 + m.TOL).long()
    return m._terminal(p, "balanced")[0]


def begin(net, c, paths, data, scope, mode):
    flip = dr.orientation(data["refs"])
    table = dr.observe(data["events"], flip)
    s = features(net, c, paths, data, mode)
    p = score(net, c, scope, mode, s, table[data["tools"]])
    if mode == "shift":
        s = {"p": p, "mass": s["q"][:, 3].clone()}
    elif mode == "rebuild":
        s = {}
    return flip, table, s, p


def amend(net, c, paths, data, scope, mode, flip, old, s):
    t = old.clone()
    t[:, -1:, 3:] = dr.observe(data["update"], flip[:, -1:])
    ids = data["tools"]
    if mode == "shift":

        def dest(x):
            return (
                (x[:, 0, 3] > 0).long() if scope == "single" else cw.setting(x[:, :, 3])
            )

        return tr.shift(s["p"], s["mass"], dest(old)[ids], dest(t)[ids])
    if mode == "rebuild":
        s = features(net, c, paths, data, mode)
    return score(net, c, scope, mode, s, t[ids])


def storage(s):
    return sum(x.numel() * x.element_size() for x in s.values())


def cycle(net, c, paths, data, scope, mode, log=None):
    start = perf_counter_ns()
    flip, table, state, p = begin(net, c, paths, data, scope, mode)
    a = action(p)
    del p
    middle = perf_counter_ns()
    q = amend(net, c, paths, data, scope, mode, flip, table, state)
    new = action(q)
    end = perf_counter_ns()
    if log is not None:
        log.append((middle - start, end - middle))
    return torch.stack((a, new, a, new))


def job(model, file, scope, mode):
    net, c, paths = setup(model)
    rows = b.unpack(file)
    model_sum = b.sha(model)
    input_sum = b.digest(b.pack(rows))
    require(rows[0]["refs"].size(1) == (1 if scope == "single" else 2), "Wrong scope")
    pre = b.peak()
    out = torch.empty(b.WARM + b.COUNT, 4, 128, dtype=torch.long)
    for i in range(b.WARM):
        out[i] = cycle(net, c, paths, rows[i], scope, mode)
    ready = b.peak()
    times, log = [], []
    start = perf_counter_ns()
    for i in range(b.COUNT):
        t = perf_counter_ns()
        out[b.WARM + i] = cycle(net, c, paths, rows[i % 4], scope, mode, log)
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


def targets(forced, table):
    index = cw.setting(forced)
    return (
        table.gather(2, index[:, None, None].expand(-1, table.size(1), 1)).squeeze(-1)
        > 0
    )


def reference(net, c, v, history, scope):
    src = w.fit.source(SEED, 1)
    other = w.fit.source(SEED, 1, change=(False, True))
    tools = v.tools
    e = ch.inputs(net, v.x, tools, history, c)
    prefix = w.fit.ff.stream(net, e.cue)
    if scope == "single":
        t = ch.single(ch.column(src.original, 1))
        forms = ch.layouts(t)[tools]
    else:
        forms = ch.layouts(w.first_three(src.original))[tools]
    all_p, err = tr.all_paths(net, e, prefix, c, forms, scope)
    output = []
    for z in (src, other):
        if scope == "single":
            signed = ch.single(ch.column(z.measured, 1))
            require(torch.equal(signed, z.truth[:, 1]), "Single relation")
            table = signed[:, None]
            reply = (signed[tools, 3] > 0).long()
        else:
            table = cw.infer(z.measured)
            require(torch.equal(table, z.truth), "Joint relation")
            reply = cw.setting(table[:, :, 3])[tools]
        truth = targets(v.forced, table[tools])
        output.append((table, truth, {k: co.pick(p, reply) for k, p in all_p.items()}))
    return output, err


def verify(model, scope):
    net, c, paths = setup(model)
    sources = dataset(scope)
    scenes = law.scene(SEED, 1, ordinary=True)
    hashes = b.digest(b.pack(sources))
    max_error = 0.0
    seen = {}
    entries = {k: [] for k in MODES}
    for name, data in zip(law.PANELS, sources, strict=True):
        ref, err = reference(net, c, scenes[name], data["history"], scope)
        max_error = max(max_error, err)
        seen[name] = {}
        for mode in MODES:
            flip, t, state, p = begin(net, c, paths, data, scope, mode)
            q = amend(net, c, paths, data, scope, mode, flip, t, state)
            check_t = t.clone()
            check_t[:, -1:, 3:] = dr.observe(data["update"], flip[:, -1:])
            require(
                torch.equal(ref[0][0], t) and torch.equal(ref[1][0], check_t),
                "Observation mismatch",
            )
            key = {
                "rebuild": "full",
                "cached": "full",
                "exact": "full",
                "shift": "transport",
            }.get(mode, mode)
            stats = {"retainedBytes": storage(state)}
            labels = []
            for phase, guess, (_, truth, expected) in zip(
                ("initial", "corrected"), (p, q), ref, strict=True
            ):
                max_error = max(max_error, co.difference(guess, expected[key]))
                pick = action(guess)
                labels.append(pick)
                require(
                    torch.equal(pick, action(expected[key])),
                    "Rounding changed decision",
                )
                bit = pick.bool()[:, None] if scope == "single" else co.bits(pick)
                correct = bit == truth
                stats[phase] = {
                    "n": correct.numel(),
                    "hits": int(correct.sum()),
                    "all": int(correct.all(1).sum()),
                }
            stats["changed"] = int((labels[0] != labels[1]).sum())
            seen[name][mode] = stats
            entries[mode].append(torch.stack(labels + labels))
    decisions = {
        k: b.decisions_hash(torch.stack(x[: b.WARM] + x * (b.COUNT // 4)))
        for k, x in entries.items()
    }
    return hashes, decisions, seen, max_error


def check(model, file):
    raw = json.loads(Path(file).read_text())
    require(
        (raw["system"], raw["warm"], raw["batches"], raw["threads"])
        == ("Darwin", 2, 24, 1),
        "Timing environment",
    )
    verify_all = {s: verify(model, s) for s in SCOPES}
    totals = {}
    for s, (_, _, seen, _) in verify_all.items():
        totals[s] = {}
        for k in MODES:
            sizes = {x[k]["retainedBytes"] for x in seen.values()}
            require(len(sizes) == 1, "Nonconstant storage")
            totals[s][k] = {
                **{
                    p: co.add([x[k][p] for x in seen.values()])
                    for p in ("initial", "corrected")
                },
                "changed": sum(x[k]["changed"] for x in seen.values()),
                "retainedBytes": sizes.pop(),
            }
    digest = b.sha(model)
    rows = []
    for (rep, s, k), row in zip(schedule(), raw["runs"], strict=True):
        require((row["round"], row["scope"], row["mode"]) == (rep, s, k), "Order")
        hashes, decisions, _, _ = verify_all[s]
        require(
            (row["input"], row["model"], row["decisions"])
            == (hashes, digest, decisions[k]),
            "Artifact mismatch",
        )
        calc = b.metrics(row["totalNs"], row["batchesNs"], row["rssBytes"])
        require(all(row[i] == v for i, v in calc.items()), "Metric mismatch")
        require(
            all(
                0 < a and 0 < z and a + z <= total
                for (a, z), total in zip(row["parts"], row["batchesNs"], strict=True)
            ),
            "Intervals",
        )
        first, update = map(sum, zip(*row["parts"], strict=True))
        stats = totals[s][k]
        hits = sum(stats[p]["hits"] for p in ("initial", "corrected"))
        pairs = sum(stats[p]["all"] for p in ("initial", "corrected"))
        rows.append(
            {
                "round": rep,
                "scope": s,
                "mode": k,
                "initialNs": first,
                "updateNs": update,
                "perCorrectNs": row["totalNs"] / (6 * hits),
                "perCompleteNs": row["totalNs"] / (6 * pairs),
                **{
                    u: row[u]
                    for u in ("totalNs", "medianNs", "p95Ns", "peakBytes", "addedBytes")
                },
            }
        )
    lookup = {(r["round"], r["scope"], r["mode"]): r for r in rows}
    vs = {}
    for s in SCOPES:
        vs[s] = {}
        for mode in MODES:
            if mode == "cached":
                continue
            item = {
                p: sum(
                    lookup[i, s, "cached"][p] < lookup[i, s, mode][p] for i in range(3)
                )
                for p in (
                    "totalNs",
                    "peakBytes",
                    "addedBytes",
                    "updateNs",
                    "perCorrectNs",
                )
            }
            item["moreCorrect"] = all(
                totals[s]["cached"][p]["hits"] > totals[s][mode][p]["hits"]
                for p in ("initial", "corrected")
            )
            vs[s][mode] = item
    return {
        "sealed": b.sha(file),
        "verified": len(rows),
        "totals": totals,
        "vs": vs,
        "timing": rows,
        "panels": {s: a[2] for s, a in verify_all.items()},
        "maxError": max(a[-1] for a in verify_all.values()),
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
