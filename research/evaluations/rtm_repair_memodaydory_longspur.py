"""LONGSPUR. Recover only the mean layer-zero change from one key group.

Full reference runs use the original residual and output projection. The
partial path slices input projections, including interleaved update rows,
and applies only the selected output columns to a mean feature difference.
Neither the full original hidden vector nor later layers are recovered.
"""

import json

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_model import Dory, recurrent
from rtm_repair_memodaydory_swamphen import maxabs, same
from rtm_repair_memodaydory_wake import fixture

SEEDS = range(4001201, 4001209)
TOL = 1e-9
ROOT = "model.layers.0."
P = ROOT + "mixer."
OUT = P + "out_proj"


def indices(cfg, group):
    m = cfg["linear_num_householder"]
    n = cfg["linear_num_value_heads"]
    h = cfg["linear_num_key_heads"]
    d = cfg["linear_key_head_dim"]
    f = cfg["linear_value_head_dim"]
    if not 0 <= group < h or n % h:
        raise ValueError("Expected a complete key group")
    r = n // h
    heads = torch.arange(group * r, (group + 1) * r)

    # The update index precedes the head index in v, k and beta.
    def rows(updates, count, width, chosen):
        return (
            torch.arange(updates * count * width)
            .reshape(updates, count, width)[:, chosen]
            .flatten()
        )

    ix = {
        "v": rows(m, n, f, heads),
        "k": rows(m, h, d, [group]),
        "q": rows(1, h, d, [group]),
        "a": heads,
        "b": rows(m, n, 1, heads),
        "z": rows(1, n, f, heads),
    }
    ix["conv"] = torch.cat(
        (ix["v"], m * n * f + ix["k"], m * n * f + m * h * d + ix["q"])
    )
    return ix


def restrict(net, group):
    ix = indices(net.c, group)
    cfg = dict(net.c, linear_num_key_heads=1, linear_num_value_heads=len(ix["a"]))
    w = {ROOT + "norm.weight": net.w[ROOT + "norm.weight"]}
    for tag in "vkqabz":
        name = P + tag + "_proj."
        for suffix in ("weight", "bias"):
            key = name + suffix
            if key in net.w:
                w[key] = net.w[key].index_select(0, ix[tag])
    for key, tag in (
        ("conv1d.weight", "conv"),
        ("A_log", "a"),
        ("dt_bias", "a"),
        ("norm.weight", "z"),
    ):
        w[P + key] = net.w[P + key].index_select(0, ix[tag])
    # The common output bias cancels exactly in a difference.
    w[OUT + ".weight"] = net.w[OUT + ".weight"].index_select(1, ix["z"])
    return Dory(cfg, w, backend=net.gdp), ix


def intervene(backend, q, k, v, g, beta, sign, heads):
    if sign not in (-1, 0, 1) or q.size(1) < 13:
        raise ValueError("Invalid intervention")
    if not sign:
        return backend(q, k, v, g, beta)
    changed = v.clone()
    vh, vi, vj = (v[:, i, -1, heads] for i in (2, 5, 8))
    changed[:, 5, -1, heads] = vi + 0.5 * sign * (vh - vi)
    # The second amount depends on the previous modified pre-gate read.
    first = backend(q[:, :8], k[:, :8], changed[:, :8], g[:, :8], beta[:, :8])
    z = first[:, 7, heads]
    rms = (z.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    changed[:, 8, -1, heads] = vj + 0.5 * (vj - vi) * torch.tanh(sign + z / rms)
    return backend(q, k, changed, g, beta)


class Tap(Dory):
    """Record normalized features, skipping the final linear map if requested."""

    def linear(self, name, x):
        if name == OUT:
            self.features = x
            if self.partial:
                return x
        return super().linear(name, x)


def run(net, x, sign, heads, partial=False):
    def hook(q, k, v, g, beta):
        return intervene(net.gdp, q, k, v, g, beta, sign, heads)

    tap = Tap(net.c, net.w, backend=hook)
    tap.partial = partial
    if partial:
        u = tap.norm(x) * net.w[ROOT + "norm.weight"]
        return (tap.mix(u, P, "linear_attention"),)
    hidden = tap.layer(x, 0)
    return tap.features, hidden


def mean(x):
    return x[:, 8:13].mean(1)


def count(x):
    return int((x.abs().flatten(1).amax(1) > TOL).sum())


def compare(net, x, group, head=None):
    """head is local within the chosen group. None changes all its heads."""
    small, ix = restrict(net, group)
    f = net.c["linear_value_head_dim"]
    r = len(ix["a"])
    if r != 2 or head not in (None, 0, 1) or x.dtype != torch.float64:
        raise ValueError("Expected two value heads and FP64 inputs")
    local = torch.arange(r) if head is None else torch.tensor([head])
    global_heads = ix["a"][local]
    selected = ix["z"]
    outside = torch.ones(net.w[OUT + ".weight"].size(1), dtype=torch.bool)
    outside[selected] = False
    out = small.w[OUT + ".weight"]

    def evaluate(s):
        return (*run(net, x, s, global_heads), *run(small, x, s, local, partial=True))

    baseline = evaluate(0)
    branches = {s: evaluate(s) for s in (1, -1)}
    undo = evaluate(0)
    full_deltas = []
    partial_deltas = []
    records = []
    for sign, branch in branches.items():
        full = mean(branch[1]) - mean(baseline[1])
        features = mean(branch[2] - baseline[2])
        partial = F.linear(features, out)
        full_deltas.append(full)
        partial_deltas.append(partial)
        errors = {
            "mean": maxabs(full - partial),
            "originalFeatures": maxabs(baseline[0][..., selected] - baseline[2]),
            "writtenFeatures": maxabs(branch[0][..., selected] - branch[2]),
            "untouchedGroups": maxabs(
                branch[0][..., outside] - baseline[0][..., outside]
            ),
            "beforeFirst": maxabs(branch[1][:, :5] - baseline[1][:, :5]),
        }
        record = {
            "sign": sign,
            "rows": len(x),
            "changed": count(full),
            "maxChange": maxabs(full),
            "errors": errors,
            "matches": max(errors.values()) <= TOL,
            "withdrawn": same(baseline, undo),
            "reapplied": same(branch, evaluate(sign)),
        }
        if head is not None:
            only = slice(head * f, (head + 1) * f)
            other = slice((1 - head) * f, (2 - head) * f)
            naive = F.linear(features[:, only], out[:, only])
            record["single"] = {
                "otherChanged": count(features[:, other]),
                "otherMax": maxabs(features[:, other]),
                "wrong": count(naive - full),
                "maxError": maxabs(naive - full),
            }
        records.append(record)
    reverse = full_deltas[0] - full_deltas[1]
    err = maxabs(reverse - (partial_deltas[0] - partial_deltas[1]))
    return {
        "group": group,
        "head": head,
        "records": records,
        "signChanged": count(reverse),
        "signMax": maxabs(reverse),
        "signError": err,
    }


def ledger(net):
    w = net.w
    rows = {tag: w[P + tag + "_proj.weight"].numel() for tag in "vkqabz"}
    rows["out"] = w[OUT + ".weight"].numel()
    kernel = w[P + "conv1d.weight"]
    cfg = net.c
    return {
        "projections": rows,
        "projectionWeights": sum(rows.values()),
        "convolutionWeights": kernel.numel(),
        "matrix": cfg["linear_num_value_heads"]
        * cfg["linear_key_head_dim"]
        * cfg["linear_value_head_dim"],
        "history": kernel.size(0) * (kernel.size(-1) - 1),
    }


def summary(items):
    records = [r for item in items for r in item["records"]]
    singles = [r["single"] for r in records if "single" in r]
    err = {k: max(r["errors"][k] for r in records) for k in records[0]["errors"]}
    err["sign"] = max(item["signError"] for item in items)
    out = {
        "signedRows": sum(r["rows"] for r in records),
        "changed": sum(r["changed"] for r in records),
        "signChanged": sum(item["signChanged"] for item in items),
        "maxChange": max(r["maxChange"] for r in records),
        "errors": err,
        "maxError": max(err.values()),
        "matches": max(err.values()) <= TOL,
        "withdrawn": all(r["withdrawn"] for r in records),
        "reapplied": all(r["reapplied"] for r in records),
    }
    if singles:
        out["single"] = {
            "signedRows": sum(r["rows"] for r in records if "single" in r),
            "otherChanged": sum(s["otherChanged"] for s in singles),
            "otherMax": max(s["otherMax"] for s in singles),
            "wrong": sum(s["wrong"] for s in singles),
            "maxError": max(s["maxError"] for s in singles),
        }
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    sizes = {}
    for seed in SEEDS:
        cfg, w, ids = fixture(seed, rows=8, length=16)
        net = Dory(cfg, w, backend=recurrent)
        x = w["model.embed_tokens.weight"][ids]
        for group in (0, 1):
            costs = {"full": ledger(net), "oneGroup": ledger(restrict(net, group)[0])}
            if sizes and sizes != costs:
                raise ArithmeticError("Inconsistent group sizes")
            sizes = costs
            for head in (None, 0, 1):
                rows.append({"seed": seed, **compare(net, x, group, head)})
    result = {
        "summary": {"inputRows": 8 * len(SEEDS), **summary(rows)},
        "bothHeads": summary([r for r in rows if r["head"] is None]),
        "byGroup": {
            str(g): summary([r for r in rows if r["group"] == g]) for g in (0, 1)
        },
        "ledger": sizes,
        "rows": rows,
        "tolerance": TOL,
        "note": (
            "The same sequences supply each group, sign and head selection. "
            "Single-head controls keep the sibling's normalized output fixed. "
            "Counts use per-row maximum absolute coordinates above tolerance. "
            "Ledger counts elements per layer or per sequence state, with one "
            "trajectory and no temporary buffers. Only the change is recovered. "
            "No savings are claimed for the original hidden output or later layers."
        ),
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
