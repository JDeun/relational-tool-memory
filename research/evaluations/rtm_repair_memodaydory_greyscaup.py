"""Recompute the full decision chain after editing a note, preserving immutable observations."""

import json
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_bluefulmar as blue
import rtm_repair_memodaydory_lumiswift as live
import torch
import torch.nn.functional as F

gate, task, g, b, z, layer, law = (
    live.gate,
    live.task,
    live.g,
    live.b,
    live.z,
    live.layer,
    live.law,
)
last, w, M = gate.last, gate.w, gate.M
SEEDS = range(118301001, 118301005)


class Packed:
    def __init__(self, base, maps):
        self.base, self.maps = base, maps
        self.key = None

    def match(self, x):
        first = x[:1, :7]
        if not torch.equal(first.expand(len(x), -1, -1), x[:, :7]):
            return False
        if self.key is None or not torch.equal(first, self.key):
            self.key = first.clone()
            P, Q, _ = self.maps
            u = self.base.norm(first) * self.base.w[last.P + "norm.weight"]
            args, _ = last.project(self.base, first, self.maps)
            self.state = last.advance(x.new_zeros((1, 4, 3, 2)), args, 0, 7)
            vk = F.linear(u[:, -3:], P)[:, :, :42]
            h = torch.cat((vk, F.linear(u[:, -3:], Q)), -1)
            self.history = (h * self.base.w[M + "conv1d.weight"][:, 0, :3].T).sum(1)
        return True

    def finish(self, x):
        P, Q, _ = self.maps
        n = len(x)
        base = self.base
        u = base.norm(x[:, -1]) * base.w[last.P + "norm.weight"]
        vk, a, beta = F.linear(u, P).split((42, 4, 12), -1)
        now0 = torch.cat((vk, F.linear(u, Q)), -1)
        v, k, q = F.silu(
            now0 * base.w[M + "conv1d.weight"][:, 0, -1] + self.history
        ).split((24, 18, 6), -1)
        q = w.unit(q.reshape(n, 2, 3)).repeat_interleave(2, dim=-2)
        k = w.unit(k.reshape(n, 1, 3, 2, 3)).repeat_interleave(2, dim=-2)
        decay = (
            -base.w[M + "A_log"].exp() * F.softplus(a + base.w[M + "dt_bias"])
        ).exp()
        args = (
            q,
            k,
            v.reshape(n, 1, 3, 4, 2),
            decay[:, None],
            beta.sigmoid().reshape(n, 1, 3, 4),
        )
        s = last.advance(self.state, args, 0, 1)
        return last.out(base, x, u, s, q), s


def grouped(base, x, logits, maps, order, cache):
    if not cache.match(x):
        return gate.route(base, x, logits, maps, order)
    B = maps[0]
    out = logits.clone()
    active = ~gate.clear(out, B.sum(0))
    count = 0
    for stage in range(2):
        for j in range(2):
            idx = torch.where(active & (order == (j ^ stage)))[0]
            if len(idx):
                out[idx] += cache.apply(x[idx], j)[0]
                count += len(idx)
                if stage == 0:
                    active[idx] = ~gate.clear(out[idx], B[1 - j])
    return out.sign(), count


def draw(rng, wires, path, rate):
    u, v, h = path
    past, notes = layer.history(rng, wires, u, rate)
    blocks = []
    for m in (u, v, h, u):
        dev, obs = layer.data.draw(rng, wires, m, rate)
        event = task.pressure(g.start(rng, dev), rng)
        x, y = g.l.extended(rng, obs, 8)
        if not blocks:
            prefix = x[:1, :7].clone()
        x[:, :7] = prefix
        blocks.append((dev, obs, event, x, y))
    return past, notes, blocks


def session(system, reader, mode):
    base, head = system[:2]
    if mode in ("memory", "external", "matched", "raw"):
        return blue.Shared(base, reader[1])
    return Packed(base, last.compile_maps(base, head))


def general(base, head, x, reader, cache, mode, table):
    if mode == "full":
        return (last.terminal(base, x, cache.maps)[0] @ head).sign(), 2 * len(x), None
    if isinstance(cache, Packed):
        if not cache.match(x):
            return (
                (last.terminal(base, x, cache.maps)[0] @ head).sign(),
                2 * len(x),
                None,
            )
        logits = x[:, -1] @ head
        idx = torch.where(~gate.clear(logits, cache.maps[2]))[0]
        if len(idx):
            logits[idx] = cache.finish(x[idx])[0] @ head
        return logits.sign(), 2 * len(idx), None
    _, maps, big = reader
    logits = x[:, -1] @ head
    if mode in ("matched", "raw"):
        order = (maps[0][:, None] - abs(logits)).amax(2).argmax(0)
    else:
        order = (gate.full(gate.plain(x, logits, maps[0]), table) @ big > 0).long()
    signs, count = grouped(base, x, logits, maps, order, cache)
    return signs, count, order


def chain(
    system,
    reader,
    params,
    past,
    notes,
    blocks,
    cache,
    mode="memory",
    fixed=None,
    audit=None,
):
    base, head, D0, net, rho, k, _wires = system
    start = now()
    state = law.start(g.evidence(net, k, past, notes), params)
    clock = [0, now() - start, 0, 0]
    trace = []
    ledger = []
    groups = 0
    for i, (dev, obs, event, x, y) in enumerate(blocks):
        t0 = now()
        p, h, _, _ = law.advance(state, g.evidence(net, k, event, obs), params)
        weights = law.mix(p, h)
        t1 = now()
        u = base.layer(x, 0)
        vec = base.layer(u, 1)
        if mode in ("raw", "dense"):
            tab = task.table(net, k, weights, obs, params)
        elif mode == "adapter":
            tab = (1 - params["eps"]) * g.fit.t.tree(
                weights @ g.P @ k[15].T, (u[:, -1] @ D0).sign().numpy()
            ) + params["eps"] / 16
        else:
            tab = live.predict(
                weights,
                rho,
                (vec[:, -1] @ reader[0]).numpy(),
                params,
                mode == "no_feedback",
            )
        signs, n, order = general(base, head, vec, reader, cache, mode, tab)
        groups += n
        post = live.control.posterior(net, event, tab)
        choice = b.t.choose(event, task.base_scores(net, post, dev, event))
        t2 = now()
        rec = z.execute(dev, event, choice) if fixed is None else fixed[i]
        ledger.append(rec)
        truth, side, seen = g.c.query(dev, dev.task)
        t3 = now()
        val = b.decode(net, rec, tab).round(12)
        pred = g.c.infer(g.c.take(val, dev.task), side, seen)
        t4 = now()
        state = law.advance(state, g.evidence(net, k, rec, obs), params)[2]
        t5 = now()
        clock[0] += t3 - t2
        clock[1] += t1 - t0 + t5 - t4
        clock[2] += t2 - t1
        clock[3] += t4 - t3
        if audit is not None:
            assert audit.match(vec)
            ref = base.layer(vec, 2)[:, -1] @ head
            packed, s = audit.finish(vec)
            assert torch.equal(signs, ref.sign())
            args, _ = g.a.layer_inputs(base, vec)
            dense = last.advance(vec.new_zeros((16, 4, 3, 2)), args)
            assert (
                float(abs(dense - s).max()) < 1.0e-10
                and float(abs(packed @ head - ref).max()) < 1.0e-10
            )
        trace.append(
            (
                p,
                h,
                state[0],
                state[1],
                order,
                rec.j,
                rec.z,
                pred,
                signs.numpy(),
                truth == pred,
                (signs == y).numpy(),
                choice,
                val,
            )
        )
    return trace, ledger, clock, groups


def same(a, b):
    return all(
        np.array_equal(x, y)
        for r, t in zip(a, b, strict=True)
        for x, y in zip(r, t, strict=True)
    )


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    par, reader = live.train(system, D, rng, rate)
    rows = []
    for path in task.paths(True):
        past, notes, blocks = draw(rng, system[-1], path, rate)
        backup = notes.copy()
        edit = notes.copy()
        edit[:40, 0] *= -1
        cache = session(system, reader, "memory")
        dense = session(system, reader, "fast")

        def run(data, fixed=None, past=past, blocks=blocks, cache=cache, dense=dense):
            return chain(
                system, reader, par, past, data, blocks, cache, fixed=fixed, audit=dense
            )

        a, logs, _, n = run(notes)
        changes = []
        for records in (logs, None):
            b0, _, _, m = run(edit, records)
            assert same(a, run(notes, records)[0])
            assert same(b0, run(edit, records)[0])
            counts = [
                sum(int((r[j] != s[j]).sum()) for r, s in zip(a, b0, strict=True))
                for j in (4, 5, 6, 7, 8, 11)
            ]
            changes.append([n, m, *counts])
        assert np.array_equal(notes, backup)
        rows.append(changes)
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, task.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
