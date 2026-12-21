"""R6818/19. Four stored queries address two live channels at the last attention layer."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoints
import rtm_repair_keymatch_data as src
import rtm_repair_pivot_reader as mod
import torch
from rtm_repair_relay_spans import masks

io, PINS = src.io, src.PINS


def retrieve(query, keys, p):
    if (
        query.ndim != 3
        or keys.shape != (len(query), 4, *query.shape[1:])
        or p.shape != keys.shape[:2]
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Four matched keys and four probabilities required")
    center = keys.double().mean(dim=1, keepdim=True)
    u = mod.unit(query.double()[:, None] - center)
    v = mod.unit(keys.double() - center)
    w = torch.softmax(4 * (u * v).sum(-1), dim=1)
    r = (w * p[..., None]).sum(1)
    return w, r


def mix(r):
    return torch.stack([r, 1 - r], dim=1)


def save_query(buf):
    def hook(module, args, out):
        if out.ndim != 4 or "q" in buf:
            raise ValueError("Unexpected pre-RoPE query shapes or repeated hook")
        buf["q"] = out[:, -1].detach().clone()

    return hook


class Match(mod.Pivot):
    def mix(self, mass):
        # Full sequence validation uses its own query at the moment of attention.
        w, r = retrieve(self.native["q"], self.keys, self.belief)
        self.live_weight = w
        return mix(r).to(mass)

    def validate(self, zero, e, want, base):
        self.native = {}
        with self.attn.q_norm.register_forward_hook(save_query(self.native)):
            logits, mass, _ = self.live(zero, e)
        diff = (logits - want).abs().amax(1)
        attn = (mass - base).abs().flatten(1).amax(1)
        return torch.stack((diff, attn), 1)


@torch.enable_grad()
def directions(slot, order):
    """Use the zero-write derivative. No fitted directions or hidden labels."""
    e = slot.x.new_zeros((len(order), 2, slot.heads, slot.width), requires_grad=True)
    buf = {}
    with slot.attn.q_norm.register_forward_hook(save_query(buf)):
        off, mass, _ = slot.read(
            torch.zeros_like(slot.x), e, fixed=torch.ones_like(e[..., 0])
        )
    (grad,) = torch.autograd.grad(mod.diff(off).sum(), e)
    g = grad[:, 0]
    v = (
        mod.unit(g)
        * (1 - 2 * order)[:, None, None]
        * (0.05 * slot.value_scale[..., None])
    )
    slot.reference = mass.detach()
    return buf["q"], off.detach(), v, (g.double() * v.double()).sum(-1)


@torch.no_grad()
def measure(slot, order, keys, p, h, full, width=8):
    slot.keys, slot.belief = keys, p
    tic = perf_counter()
    query, off, v, derivative = directions(slot, order)
    w, r = retrieve(query, keys, p)
    elapsed = perf_counter() - tic
    b = len(h)
    expanded = slot.expanded(width)
    zero = torch.zeros_like(expanded.x)
    fixed = mix(r).repeat_interleave(width, dim=0)
    uniform = mix(p.mean(1, keepdim=True).expand_as(r)).repeat_interleave(width, dim=0)
    times = []

    def pair(part, weights=fixed):
        begin = perf_counter()
        e = mod.values(v, part).flatten(0, 1)
        logits = torch.stack(
            [expanded.read(zero, e * sign, fixed=weights)[0] for sign in (1, -1)], dim=1
        )
        times.append(perf_counter() - begin)
        return logits.reshape(b, width, 2, 2).transpose(1, 2)

    table = []
    for batch in h.split(width, dim=1):
        parts = [
            pair(batch),
            pair(batch, uniform),
            pair(batch * batch.new_tensor([1, 0])),
            pair(batch * batch.new_tensor([0, 1])),
        ]
        bad = batch.clone()
        bad[:, :, 0] *= -1
        parts.append(pair(bad))
        bad[:, :, 0] *= -1
        parts.append(pair(bad))
        table.append(torch.stack(parts, 1))
    bank = torch.cat(table, dim=3)
    torch.testing.assert_close(bank[:, 0], bank[:, 5], rtol=0, atol=0)
    out = {
        "query": query,
        "off": off,
        "weight": w,
        "r": r,
        "derivative": derivative,
        "logits": bank.reshape(b, 6, 2, 2, 2, 16, 2),
        "ratio": v.norm(dim=-1) / slot.value_scale,
    }
    if full:
        values = mod.values(v, h[:, :1])[:, 0]
        checks = []
        for s, expected in ((0, off), (1, bank[:, 0, 0, 0]), (-1, bank[:, 0, 1, 0])):
            checks.append(
                slot.validate(
                    torch.zeros_like(slot.x), s * values, expected, slot.reference
                )
            )
        out["live"] = torch.stack(checks, dim=1)
    timing = np.r_[elapsed, np.reshape(times, (-1, 6)).sum(0)]
    return {k: a.detach().cpu().numpy() for k, a in out.items()}, timing


def finish(result, data, j):
    def balance(x):
        return 0.5 * (x[::2] - x[1::2])

    def gap(x):
        return x[..., 0].astype(float) - x[..., 1]

    h = data["history"].sum(-1)
    x, y = np.moveaxis(h, -1, 0)
    ab = gap(result["logits"])
    bank = balance((ab[:, :, 0] - ab[:, :, 1]) / 2).swapaxes(0, 1)
    disabled = np.broadcast_to(
        balance(gap(result["off"]))[:, None, None, None], x.shape
    )
    tic = perf_counter()
    r = result["r"]
    dx, dy = np.repeat(h, 2, axis=0).transpose(4, 0, 1, 2, 3)
    u = dx[..., None] * r[:, None, None, None, :] - dy[..., None] * (
        1 - r[:, None, None, None, :]
    )
    tangent = balance((u * result["derivative"][:, None, None, None, :]).sum(-1))
    time1 = perf_counter() - tic
    tic = perf_counter()
    lex = (data["lexical"] * data["p"][j, data["index"]]).sum(-1)
    plain = r.reshape(48, 2, -1).mean((1, 2))
    extra = [disabled, tangent]
    for t in (plain, np.full(48, 0.5), lex):
        q = t[:, None, None, None]
        extra.append(q * x - (1 - q) * y)
    result["margin"] = np.concatenate((bank, np.stack(extra)))
    result["directSeconds"] = np.array([time1, perf_counter() - tic])


@torch.no_grad()
def capture(net, tok, anchor, ids):
    rows = None
    seen = []
    qnorm = net.model.language_model.layers[-1].self_attn.q_norm
    for ix, tokens in checkpoints.batches(tok, anchor):
        buf = {}
        with qnorm.register_forward_hook(save_query(buf)):
            net(input_ids=tokens, use_cache=False, logits_to_keep=1)
        q = buf["q"]
        if rows is None:
            rows = q.new_empty((len(anchor), *q.shape[1:]))
        rows[ix] = q
        seen.extend(ix)
    np.testing.assert_array_equal(np.sort(seen), np.arange(96))
    return rows


@torch.no_grad()
def run(name, model, root, out):
    torch.set_num_threads(4)
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = 6818 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    f = root / src.DEST.name
    data = io.load(f, PINS[6817])
    ref = root / f"rtm-autoresearch-{6774 + j}-prefix-repair-cautious-{name}.json"
    if (
        io.sha(ref) != PINS[6774 + j]
        or json.loads(f.read_text())["registration"] != src.REG
    ):
        raise ValueError("Unexpected source registration")
    net, tok, rev, mapped = checkpoints.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != json.loads(ref.read_text())["revision"]
    ):
        raise ValueError("Unfrozen or unexpected checkpoint")
    versions = [p._version for p in net.parameters()]
    ids, prefix = checkpoints.alternatives(tok)
    start = perf_counter()
    old = capture(net, tok, data["anchor"], ids)
    capture_time = perf_counter() - start
    print("anchor", old.shape, capture_time, flush=True)
    result = {"oldQuery": old.cpu().numpy()}
    seen = []
    timing = []
    for first, stop in ((0, 4), (4, 96)):
        for ix, tokens in checkpoints.batches(tok, data["prompt"][first:stop]):
            idx = np.array(ix) + first
            order = data["order"][idx]
            mask = masks(tok, data["prompt"][idx], order, tokens)
            reader = Match(net, name, tokens, mask, ids)
            key = data["index"][idx // 2]
            h = torch.from_numpy(data["history"][idx // 2].reshape(len(idx), 64, 2, 2))
            rows, duration = measure(
                reader,
                torch.from_numpy(order),
                old[2 * key + order[:, None]],
                torch.from_numpy(data["p"][j, key]),
                h,
                first == 0,
            )
            for k, a in rows.items():
                if k not in result:
                    result[k] = np.empty(
                        (4 if k == "live" else 96, *a.shape[1:]), a.dtype
                    )
                result[k][idx] = a
            timing.append(duration)
            seen.extend(idx)
            print("read", len(seen), "/96", round(perf_counter() - tic, 2), flush=True)
    np.testing.assert_array_equal(np.sort(seen), np.arange(96))
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Weights changed")
    finish(result, data, j)
    result["timing"] = np.stack(timing)
    if result["margin"].shape != (len(src.ARMS), 48, 2, 2, 16) or any(
        not np.isfinite(v).all() for v in result.values()
    ):
        raise ValueError("Invalid reader output")
    io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "sources": [PINS[6774 + j], PINS[6817]],
            "seconds": perf_counter() - tic,
            "anchorSeconds": capture_time,
            "arms": src.ARMS,
            "ids": ids,
            "prefix": prefix,
            "heads": reader.heads,
            "width": reader.width,
            "layout": "Pre-RoPE queries by display, head and dimension. Weight adds key before head. Logits by display, bank, write sign, damage, population, path, option. Margin by arm, new request, damage, population and path. Three full-pass comparisons of logits and attention mass for the first four displays. Timing excludes shared projections from direct estimates and is not a throughput benchmark.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
