"""BISMUTH. Retain just a query or replay an uncommitted token on demand."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_palladium as p
import torch

g = p.g
l = p.l
SEEDS = (1714101, 1714102, 1714103)


class Pending(NamedTuple):
    stored: tuple
    idx: torch.Tensor
    ids: torch.Tensor
    query: torch.Tensor | None


def shorter(path, ids, previous, replay):
    stored = path.result.stored
    idx = path.pending
    if replay:
        initial = p.subset(previous[:1], idx)[0]
        stored = (p.replace(stored[0], idx, initial), *stored[1:])
    return Pending(stored, idx, ids[idx], None if replay else path.fields[2])


def size(buf):
    return sum(v.numel() * v.element_size() for v in buf[1:] if v is not None)


def restore(nets, buf, demand, wrong=False):
    counts = Counter()
    take = demand[buf.idx]
    idx = buf.idx[take]
    stored = buf.stored
    if len(idx):
        ids = buf.ids[take]
        if wrong:
            ids = 4 + (ids - 3) % 3
        x = nets[0].w["model.embed_tokens.weight"][ids]
        if buf.query is None:
            prev = p.subset(stored[:1], idx)[0]
            saved, u, r = g.project(nets[0], prev, x, counts)
            stored = (p.replace(stored[0], idx, saved), *stored[1:])
        else:
            counts["norm_only"] += len(idx)
            u = nets[0].norm(x) * nets[0].w["model.layers.0.norm.weight"]
            r = buf.query[take]
        stored, _ = p.suffix(nets, stored, idx, (x, u, r), counts)
    return stored, len(idx), counts


def errors(stack, stored, full, idx):
    if not len(idx):
        return {"cache": 0, "output": 0, "state": 0}
    a = p.token5(stack, stored, idx)
    b = p.token5(stack, full.stored, idx)
    return {
        "cache": p.cache_diff(p.subset(stored, idx), p.subset(full.stored, idx))[
            "rows"
        ],
        "output": g.diff(a.hidden, b.hidden)["rows"],
        "state": p.cache_diff(a.stored, b.stored)["rows"],
    }


def audit(stack, ids, path, full, replay):
    buf = shorter(path, ids, stack.prev, replay)
    ref = path.result.costs
    base = ref["index_bytes"] + ref["retained_bytes"]
    if size(buf) >= base:
        raise ArithmeticError("no reduction")
    cases = []
    seq = torch.arange(len(ids))
    for demand in (seq < 0, seq % 2 == 0, seq >= 0):
        idx = demand.nonzero().flatten()
        normal, k, counts = p.restore(stack, path, demand)
        restored, n, extra = restore(stack.nets, buf, demand)
        wrong, _, _ = restore(stack.nets, buf, demand, True)
        check = errors(stack, restored, full, idx)
        if (
            any(check.values())
            or any(errors(stack, normal, full, idx).values())
            or k != n
        ):
            raise ArithmeticError("continuation")
        if extra["project"] != counts["project"] + replay * n or extra[
            "norm_only"
        ] != n * (not replay):
            raise ArithmeticError("accounting")
        cases.append(
            {
                "requested": len(idx),
                "restored": n,
                "errors": check,
                "misbound": errors(stack, wrong, full, idx),
                "project": ref["project"] + extra["project"],
                "mlp": ref["mlp"] + extra["mlp"],
                "baseline_project": ref["project"] + counts["project"],
                "norm_only": extra["norm_only"],
            }
        )
    return {"bytes": size(buf), "original_bytes": base, "cases": cases}


@torch.no_grad()
def trial(seed):
    rows = l.grid((1.75, 3.75, 6.25)).repeat_interleave(3, dim=0)
    ids = torch.tensor([4, 5, 6]).repeat(len(rows) // 3)
    a = g.prepare(seed, len(rows))
    x = a.nets[0].w["model.embed_tokens.weight"][ids]
    stack = a._replace(word=x)
    gate = l.initial(seed, True)
    late = l.initial(seed, False)

    def choose(first):
        return torch.arange(len(first)) % 4 == 0

    full = l.run(stack, rows, 0, gate, late, choose)
    result = {}
    for mode in ("direct", "matrix"):
        path = p.defer(stack, rows, gate, late, choose, mode)
        now = path.result
        err = max(p.a.error(now.first, full.first), p.a.error(now.last, full.last))
        if not torch.equal(now.selected, full.selected) or not torch.equal(
            now.last >= 0, full.last >= 0
        ):
            raise ArithmeticError("route mismatch")
        result[mode] = {
            "error": err,
            "temporary": now.costs["temporary_elements"],
            "query": audit(stack, ids, path, full, False),
            "replay": audit(stack, ids, path, full, True),
        }
    if any(
        result["direct"][key] != result["matrix"][key] for key in ("query", "replay")
    ):
        raise ArithmeticError("not shared")
    return {
        "seed": seed,
        "rows": len(ids),
        "selected": int(full.selected.sum()),
        "input_bytes": ids.numel() * ids.element_size(),
        "word_bytes": x.numel() * x.element_size(),
        "full": full.costs,
        **result,
    }


if __name__ == "__main__":
    g.f.u.setup()
    print(json.dumps([trial(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
