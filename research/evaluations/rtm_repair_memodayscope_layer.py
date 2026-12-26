"""Separate a value-blind internal choice from the subsequent memory write."""

import math

import rtm_repair_memodaycontext_layer as baseline
import torch
from rtm_repair_memomatrix_layer import pick, rms
from torch import nn
from torch.nn import functional as F

ROUTES = ("steer", "linearH", "mlp", "linearF")
WRITES = ("internal", "external", "direct")
STEPS = baseline.STEPS
BATCH = baseline.BATCH


def source_logits(tail, rec, direction):
    h = rec["h"]
    change = rms(h) * direction
    return tail.project(tail.replay(h + change, rec["skip"], rec["aux"])), change


def contrast(a, b):
    return (a[:, 0] - a[:, 1]) - (b[:, 0] - b[:, 1])


def read_source(tail, a, b, direction):
    left, da = source_logits(tail, a, direction)
    right, db = source_logits(tail, b, direction)
    return contrast(left, right), torch.stack((left, right)), torch.stack((da, db))


def write(tail, rec, values, day, path):
    if path == "internal":
        return source_logits(tail, rec, values[day])
    change = rms(rec["final"]) * values[day]
    if path == "external":
        return tail.external(rec["final"], change), change
    if path == "direct":
        return tail.project(change), change
    raise ValueError("Unknown value writer")


def inputs(a, b):
    return {k: a[k].float() - b[k].float() for k in ("h", "final")}


def normalized(x, center):
    z = x - center
    return z / rms(z)


def lookup(score, pair):
    return torch.where(score >= 0, pair[:, 0], pair[:, 1])


def linear(x, vector):
    return (x @ vector) / math.sqrt(x.shape[-1])


def fit(tail, a, b, pairs, y, seed, mode):
    if (
        y.shape != (128, 32)
        or pairs.shape != (32, 2)
        or len(a["h"]) != 128
        or len(b["h"]) != 128
    ):
        raise ValueError("Only 128 training notices and 32 training orders")
    if mode not in ROUTES + WRITES:
        raise ValueError("Unknown arm")
    if any(x.dtype != torch.long or x.min() < 0 or x.max() > 7 for x in (y, pairs)):
        raise ValueError("Expected integer day codes from 0 to 7")
    choose = y == pairs[None, :, 0]
    if not torch.equal(~choose, y == pairs[None, :, 1]) or not torch.equal(
        choose, choose[:, :1].expand_as(choose)
    ):
        raise ValueError("Only unique source labels can train the selector")
    device = y.device
    torch.manual_seed(seed)
    width = tail.width
    if mode == "mlp":
        param = baseline.Binding(width, True).to(device)
        params = param.parameters()
    else:
        shape = (8, width) if mode in WRITES else (width,)
        param = nn.Parameter(torch.randn(shape, device=device) * 0.01)
        params = [param]
    opt = torch.optim.AdamW(
        params,
        lr=0.004 if mode in WRITES or mode == "steer" else 0.0015,
        weight_decay=0.01,
        foreach=False,
    )
    x = inputs(a, b)["final" if mode == "linearF" else "h"]
    x = normalized(x, x.mean(0))
    history = []
    with torch.enable_grad():
        for t, ix in enumerate(baseline.schedule(seed, device)):
            if t in (256, 352):
                opt.param_groups[0]["lr"] *= 0.35
            p, o = ix // 32, ix % 32
            if mode in WRITES:
                labels = y[p, o]
                logits, _ = write(tail, pick(a, p), param, labels, mode)
                loss = F.cross_entropy(logits, labels)
            else:
                if mode == "steer":
                    margin = read_source(tail, pick(a, p), pick(b, p), param)[0]
                elif mode == "mlp":
                    margin = param.score(x[p])
                else:
                    margin = linear(x[p], param)
                loss = F.binary_cross_entropy_with_logits(margin, choose[p, o].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append(loss.detach())
    if mode == "mlp":
        param = param.eval().requires_grad_(False)
    else:
        param = param.detach()
    return param, torch.stack(history)


def all_days(tail, rec, values, path):
    day = torch.arange(8, device=values.device)
    output = []
    for idx in torch.arange(len(rec["h"]), device=values.device).split(64):
        logits, _ = write(
            tail,
            pick(rec, idx.repeat_interleave(8)),
            values,
            day.repeat(len(idx)),
            path,
        )
        output.append(logits.view(-1, 8, 8))
    return torch.cat(output)


def evaluated(tail, a, b, weights, centers):
    steer, logits, changes = read_source(tail, a, b, weights["steer"])
    zero = contrast(a["logits"], b["logits"])
    x = {k: normalized(v, centers[k]) for k, v in inputs(a, b).items()}
    scores = torch.stack(
        (
            steer,
            zero,
            linear(x["h"], weights["linearH"]),
            weights["mlp"].score(x["h"]),
            linear(x["final"], weights["linearF"]),
        )
    )
    return scores, logits, changes


def replace(tail, rec, weights, margin, pairs):
    # Run the internal writer again after a changed receipt; do not replay a saved answer.
    values = []
    for p in torch.arange(len(margin), device=margin.device).split(16):
        day = torch.where(margin[p, None] >= 0, pairs[None, :, 0], pairs[None, :, 1])
        logits, _ = write(
            tail,
            pick(rec, p.repeat_interleave(len(pairs))),
            weights["internal"],
            day.flatten(),
            "internal",
        )
        values.append(logits.reshape(len(p), len(pairs), 8))
    return torch.cat(values)
