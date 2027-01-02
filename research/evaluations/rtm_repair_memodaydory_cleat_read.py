"""CLEAT. Route an isolated instruction through selected native MLP channels.

All alternatives share input-only computation. The two channel banks are
learned on the training split before any evaluation feature is prepared.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_cleat_memory import (
    changes,
    reroute,
    reverse,
    select,
    unpaired,
)
from rtm_repair_memodaydory_luff_read import controls, identical, isolate, pool, prepare

ROOT = "model.layers.3."
WIDTH = 128


@dataclass
class Batch:
    x: torch.Tensor
    spans: list
    plain: torch.Tensor
    bag: torch.Tensor
    cost: torch.Tensor
    full: torch.Tensor
    channel: torch.Tensor


def layout(prompts, history):
    role, m, weak = select(history)
    parts, lookup = isolate(prompts, history)
    if len(parts) != 256 or lookup.shape != (1024, 2) or len(role) != 16:
        raise ValueError("Unexpected CLEAT split")
    t, front = np.asarray(history["slots"]).T
    if not np.isin(t, np.arange(len(role))).all():
        raise ValueError("Unknown context")
    owners = np.full(len(parts), -1, dtype=np.int64)
    contexts = [set() for _ in parts]
    for ctx, pair in zip(t, lookup, strict=True):
        for idx in pair:
            if owners[idx] not in (-1, ctx // 2):
                raise ValueError("Context crosses devices")
            owners[idx] = ctx // 2
            contexts[idx].add(ctx)
    markers = [set() for _ in range(8)]
    for i, (name, _, _) in enumerate(parts):
        if owners[i] < 0 or len(contexts[i]) != 2:
            raise ValueError("Missing mode")
        markers[owners[i]].add(name)
    if any(len(z) != 2 for z in markers) or len(set.union(*markers)) != 16:
        raise ValueError("Expected two localized device markers")
    chosen = (front != role[t]).astype(int)
    idx = np.arange(len(t))
    selected = {
        "chosen": lookup[idx, chosen],
        "other": lookup[idx, 1 - chosen],
        "front": lookup[:, 0],
        "back": lookup[:, 1],
        "role": role[t],
        "m": m[t],
        "weak": weak[t],
    }
    return parts, selected


def prefix(net, tokenizer, parts):
    x, spans, plain, bag, cost = prepare(net, tokenizer, parts)
    u = net.norm(x) * net.w[ROOT + "norm.weight"]
    z = F.relu(net.linear(ROOT + "mixer.up_proj", u)).square()
    full = x + net.linear(ROOT + "mixer.down_proj", z)
    avg = torch.stack(
        [row[: b - 1].mean(0) for row, (_, b) in zip(z, spans, strict=True)]
    )
    return Batch(x, spans, plain, bag, cost, full, avg)


def learn(batches, info, training, width=WIDTH):
    y = 2 * changes(training["calls"]) - 1
    if y.shape != info["m"].shape or y.ndim != 1:
        raise ValueError("Training split only")
    z = torch.cat([b.channel for b in batches]).double()
    features = F.normalize(z[info["chosen"]], dim=1)
    if features.shape[1] < 2 * width or not torch.isfinite(features).all():
        raise ValueError("Invalid channel features")
    canonical = torch.as_tensor(y * info["m"], dtype=z.dtype)
    order = torch.argsort(
        (features * canonical[:, None]).mean(0), descending=True, stable=True
    )
    return torch.stack([order[:width], order[-width:]])


def routed(net, batch, bank):
    x = batch.x
    end = torch.tensor([b - 1 for _, b in batch.spans])
    body = torch.arange(x.shape[1])[None, :] < end[:, None]
    up = net.w[ROOT + "mixer.up_proj.weight"].index_select(0, bank)
    down = net.w[ROOT + "mixer.down_proj.weight"].index_select(1, bank)
    u = net.norm(x[body]) * net.w[ROOT + "norm.weight"]
    h3 = batch.full.clone()
    h3[body] = x[body] + F.linear(F.relu(F.linear(u, up)).square(), down)
    return h3, net.layer(h3, 4)


def collect(net, batches, banks, split):
    early, full, internal, branch, output = [], [], [], [], []
    checks = {"last3Preserved": True, "lastTokenMovedAll": True}
    for j, b in enumerate(batches):
        early.append(pool(b.x, b.spans))
        full.append(pool(b.plain, b.spans))
        paths = [routed(net, b, bank) for bank in banks]
        idx = torch.arange(len(b.x)), torch.tensor([end - 1 for _, end in b.spans])
        checks["last3Preserved"] &= all(
            torch.equal(h3[idx], b.full[idx]) for h3, _ in paths
        )
        checks["lastTokenMovedAll"] &= bool(
            (paths[0][1][idx] != paths[1][1][idx]).any(-1).all()
        )
        internal.append(torch.stack([pool(h4, b.spans) for _, h4 in paths]))
        branch.append(torch.stack([pool(h3, b.spans) for h3, _ in paths]))
        output.append(
            torch.stack([pool(b.plain + (h3 - b.full), b.spans) for h3, _ in paths])
        )
        print("completed batch", 32 * split + j, flush=True)
    data = {
        "direct2": torch.cat(early),
        "zero": torch.cat(full),
        "channel": torch.cat([b.channel for b in batches]),
        "lexical": torch.cat([b.bag for b in batches]),
        "cost": torch.cat([b.cost for b in batches]),
        "internal": torch.cat(internal, dim=1),
        "branch": torch.cat(branch, dim=1),
        "output": torch.cat(output, dim=1),
    }
    return data, checks


def corrected(history):
    """Reverse measurements via individual evidence edits. Verify locality."""
    original = select(history)
    flipped = history
    for t in range(len(original[0])):
        flipped = reverse(flipped, t)
    role, sign, weak = select(flipped)
    opposite = all(
        np.array_equal(a, b) for a, b in zip((role, -sign, weak), original, strict=True)
    )
    single = reverse(history, 0)
    edited = select(single)
    same = all(
        np.array_equal(a[1:], b[1:]) for a, b in zip(edited, original, strict=True)
    )
    role_only = select(reroute(history, 0))
    expected = original[0].copy()
    expected[0] ^= 1
    rerouted = all(
        np.array_equal(a, b)
        for a, b in zip(role_only, (expected, *original[1:]), strict=True)
    )
    return flipped, {
        "otherToolsSame": same and edited[1][0] == -original[1][0],
        "onlySlotChanged": rerouted,
        "onlySignChanged": opposite,
    }


def replay(net, batches, banks, history, info, baseline, n=8):
    flipped, checks = corrected(history)
    contexts = np.asarray(history["slots"])[:n, 0]
    positions = info["chosen"][:n]

    def run(h):
        role, m, _ = select(h)
        if not np.array_equal(role[contexts], info["role"][:n]):
            raise ValueError("Changed role during sign-only edit")
        indices = (m[contexts] < 0).astype(int)
        paths = {}
        rows = []
        states = []
        for idx, bank in zip(positions, indices, strict=True):
            j, slot = divmod(int(idx), 8)
            key = j, int(bank)
            if key not in paths:
                batch = batches[j]
                path = routed(net, batch, banks[bank])
                paths[key] = path, pool(path[-1], batch.spans)
            path, vec = paths[key]
            states.extend(s[slot] for s in path)
            rows.append(vec[slot])
        return states, torch.stack(rows)

    a, b, c, d = [run(h) for h in (history, flipped, history, flipped)]
    order = (info["m"][:n] < 0).astype(int)
    checks.update(
        baselineStates=torch.equal(a[1], baseline[order, positions]),
        oppositeStates=torch.equal(b[1], baseline[1 - order, positions]),
        restoredStates=identical(a[0], c[0]),
        reappliedStates=identical(b[0], d[0]),
        correctionStatesChanged=all(
            any(
                not torch.equal(left, right)
                for left, right in zip(a[0][i::2], b[0][i::2], strict=True)
            )
            for i in (0, 1)
        ),
    )
    return torch.stack([s[1] for s in (a, b, c, d)]), {
        k: bool(v) for k, v in checks.items()
    }


@torch.inference_mode()
def capture(checkpoint, prompts, histories, train):
    from rtm_repair_memodaydory_duet_capture import load_native
    from tokenizers import Tokenizer

    if len(prompts) != 2048 or len(histories) != 2:
        raise ValueError("Expected separate panels")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    net = load_native(checkpoint, prefill=True)
    if net.c["layer_types"][3] != "mlp" or any(
        ROOT + "mixer." + op + ".bias" in net.w for op in ("up_proj", "down_proj")
    ):
        raise ValueError("Expected bias-free MLP")
    checks = {
        "generalIdentity": controls(net, tokenizer),
        "balancedMarginals": all(unpaired(h) for h in histories),
    }
    blocks = []
    for s, history in enumerate(histories):
        parts, indices = layout(prompts[s * 1024 : (s + 1) * 1024], history)
        batches = []
        for j in range(32):
            batches.append(prefix(net, tokenizer, parts[8 * j : 8 * j + 8]))
            print("completed prefix", 32 * s + j, flush=True)
        if s == 0:
            banks = learn(batches, indices, train)
        block, stats = collect(net, batches, banks, s)
        if s:
            restore, audit = replay(
                net, batches, banks, history, indices, block["internal"]
            )
            checks.update(audit)
            checks.update(stats)
        for name, v in indices.items():
            offset = s * 256 if name in {"chosen", "other", "front", "back"} else 0
            block[name] = torch.as_tensor(v + offset)
        blocks.append(block)
    result = {
        name: torch.cat(
            [b[name] for b in blocks], dim=int(name in {"internal", "branch", "output"})
        ).numpy()
        for name in blocks[0]
    }
    result.update(restore=restore.numpy(), banks=banks.numpy())
    return result, checks
