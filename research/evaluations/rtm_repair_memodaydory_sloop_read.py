"""SLOOP. Causal writes into the live prefix of the selected setting.

All rows run through block 2. The selected span is the only input to 3 and
4 for the compact arms. Full arms retain the original causal prefix.
No validation labels, translation IDs or responses are accepted.
"""

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def changes(observations):
    x = np.asarray(observations)
    if x.shape[-2:] != (2, 3) or not np.isin(x, [0, 1]).all():
        raise ValueError("Invalid intervention records")
    effects = x[..., 1:] != x[..., :1]
    if not (effects.sum(-1) == 1).all():
        raise ValueError("Need one effective input per epoch")
    return effects[..., 0, 0] != effects[..., 1, 0]


def repair(history):
    result = copy.deepcopy(history)
    trials = result["calibration"]
    bits = changes(trials)
    for tool, slot, trial in np.argwhere(bits != (bits.sum(-1, keepdims=True) >= 2)):
        row = trials[tool][slot][trial][1]
        row[1], row[2] = row[2], row[1]
    return result


def select(history):
    bits = changes(history["calibration"])
    if bits.ndim != 3 or bits.shape[1:] != (2, 3):
        raise ValueError("Expected two named fields tested three times")
    slots = np.asarray(history["slots"])
    tool, front = slots.T
    if (
        not np.isin(front, [0, 1]).all()
        or not np.isin(tool, np.arange(len(bits))).all()
    ):
        raise ValueError("Unexpected setting index")
    rates = bits.mean(-1)
    gap = rates[tool, front] - rates[tool, 1 - front]
    return (gap < 0).astype(int), np.abs(gap)


def direction(states, training):
    tags = changes(training["calls"])
    if tags.shape != (len(states),) or not tags.any() or tags.all():
        raise ValueError("Both classes required")
    x = F.normalize(states.double(), dim=-1)
    mask = torch.from_numpy(tags)
    d = x[mask].mean(0) - x[~mask].mean(0)
    if not torch.isfinite(d).all() or d.norm() < 1e-12:
        raise ArithmeticError("Undetermined direction")
    return F.normalize(d, dim=0).float()


def encode(tokenizer, parts):
    if len(parts) != 5:
        raise ValueError("Expected marker then two header/predicate pairs")
    ids = [1]
    offsets = []
    for part in parts:
        tokens = tokenizer.encode(part, add_special_tokens=False).ids
        if not tokens:
            raise ValueError("Empty segment")
        offsets.append(len(ids))
        ids.extend(tokens)
    offsets.append(len(ids))
    return torch.tensor(ids), (tuple(offsets[1:4]), tuple(offsets[3:6]))


def pool(row, span):
    _, begin, end = span
    return torch.cat((row[begin:end].mean(0), row[end - 1]))


def write(x, ends, rho, d):
    if d.shape != (x.shape[-1],) or len(ends) != len(x) or len(rho) != len(x):
        raise ValueError("Mismatched routing dimensions")
    mask = torch.arange(x.size(1))[None, :] < torch.as_tensor(ends)[:, None] - 1
    strength = torch.as_tensor(rho, dtype=x.dtype)[:, None]
    norm = x.norm(dim=-1)
    proj = F.normalize(x, dim=-1) @ d
    gate = (0.5 * strength * norm * torch.tanh(math.sqrt(d.numel()) * proj)) * mask
    return gate[..., None] * d


def suffix(net, x):
    middle = net.layer(x, 3)
    return middle, net.layer(middle, 4)


def compact(net, rows, choice, strength, d):
    if not (len(rows) == len(choice) == len(strength)):
        raise ValueError("Mismatched batch")
    parts = []
    spans = []
    for (_, bounds, h), which in zip(rows, choice, strict=True):
        a, b, c = bounds[which]
        parts.append(h[a:c])
        spans.append((0, b - a, c - a))
    x = torch.nn.utils.rnn.pad_sequence(parts, batch_first=True)
    delta = write(x, [s[2] for s in spans], strength, d)
    written = x + delta
    h3, h4 = suffix(net, written)
    return (written, h3, h4), spans, delta


def features(x, spans):
    return torch.stack([pool(row, span) for row, span in zip(x, spans, strict=True)])


def general_check(net, tokenizer):
    controls = (
        "Name two seasons.",
        "What is a triangle?",
        "무지개는 어떤 색인가요?",
        "작은 새를 묘사해 주세요.",
    )
    ids = [
        torch.tensor([1] + tokenizer.encode(s, add_special_tokens=False).ids)
        for s in controls
    ]
    batch = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)

    def run(active):
        h = net.w["model.embed_tokens.weight"][batch]
        for j in range(3):
            h = net.layer(h, j)
        if active:
            return route(net, h, None)
        return net.layer(net.layer(h, 3), 4)

    return torch.equal(run(True), run(False))


def route(net, x, delta):
    return suffix(net, x if delta is None else x + delta)[1]


def replay(net, rows, history, d, baseline):
    outputs = []
    for h in (history, repair(history), history, repair(history)):
        choice, rho = select(h)
        states, spans, _ = compact(net, rows, choice[: len(rows)], rho[: len(rows)], d)
        outputs.append((states, features(states[-1], spans)))

    def identical(u, v):
        return all(
            a.numpy().tobytes() == b.numpy().tobytes()
            for a, b in zip(u, v, strict=True)
        )

    proof = {
        "baselineStates": identical(outputs[0][0], baseline),
        "restoredStates": identical(outputs[0][0], outputs[2][0]),
        "reappliedStates": identical(outputs[1][0], outputs[3][0]),
        "correctionStatesChanged": all(
            not torch.equal(a, b)
            for a, b in zip(outputs[0][0], outputs[1][0], strict=True)
        ),
    }
    return torch.stack([y for _, y in outputs]), proof


def inspect_batch(net, rows, choice, rho, d):
    ids = torch.nn.utils.rnn.pad_sequence([item[0] for item in rows], batch_first=True)
    prefix = torch.nn.utils.rnn.pad_sequence(
        [item[2] for item in rows], batch_first=True
    )
    whole = route(net, prefix, None)
    arm = {}
    for pos, name in enumerate(("front", "back")):
        arm[name] = features(whole, [bounds[pos] for _, bounds, _ in rows])
    idx = torch.arange(len(rows))
    w = torch.as_tensor(choice)
    arm["matched4"] = torch.stack((arm["front"], arm["back"]), 1)[idx, w]
    chosen = [r[1][i] for r, i in zip(rows, choice, strict=True)]
    arm["matched2"] = features(prefix, chosen)
    arm["lexical"] = torch.stack(
        [
            torch.bincount(ids[j, b:c] % 1024, minlength=1024).float()
            for j, (_, b, c) in enumerate(chosen)
        ]
    )
    main, spans, delta = compact(net, rows, choice, rho, d)
    arm["internal"] = features(main[-1], spans)
    same, alt, _ = compact(net, rows, choice, np.zeros_like(rho), d)
    if alt != spans:
        raise AssertionError("Control changed selected positions")
    arm["zero"] = features(same[-1], spans)
    arm["output"] = features(same[-1] + delta, spans)
    reverse, other, _ = compact(net, rows, choice, -rho, d)
    arm["reversed"] = features(reverse[-1], other)
    opposite, inv, _ = compact(net, rows, 1 - choice, rho, d)
    arm["inverted"] = features(opposite[-1], inv)
    ends = torch.tensor([s[2] - 1 for s in spans])
    if not torch.equal(main[0][idx, ends], same[0][idx, ends]):
        raise ArithmeticError("Intervention touched the final token")
    moved = (main[-1][idx, ends] != same[-1][idx, ends]).any(-1)
    cost = torch.tensor(
        [
            [len(item[0]), a[2], prefix.size(1), main[0].size(1)]
            for item, a in zip(rows, spans, strict=True)
        ]
    )
    return arm, main, moved, cost


def prefix_batches(net, tokenizer, prompts, offset):
    for i in range(0, len(prompts), 8):
        parts = [encode(tokenizer, s) for s in prompts[i : i + 8]]
        ids = torch.nn.utils.rnn.pad_sequence(
            [item[0] for item in parts], batch_first=True
        )
        x = net.w["model.embed_tokens.weight"][ids]
        for j in range(3):
            x = net.layer(x, j)
        if not torch.isfinite(x).all():
            raise ArithmeticError("Nonfinite prefix")
        print("completed prefix", offset + i // 8, flush=True)
        yield [
            (idx, b, h[: len(idx)].clone())
            for (idx, b), h in zip(parts, x, strict=True)
        ]


def capture(checkpoint: Path, prompts, histories, train):
    from rtm_repair_memodaydory_duet_capture import load_native
    from tokenizers import Tokenizer

    if (
        len(prompts) != 1024
        or any(len(h["slots"]) != 512 for h in histories)
        or len(histories) != 2
    ):
        raise ValueError("Wrong split")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    net = load_native(checkpoint, prefill=True)
    arms = {}
    stats = []
    moved = []
    with torch.inference_mode():
        flags = {"generalIdentity": general_check(net, tokenizer)}
        train_batches = list(prefix_batches(net, tokenizer, prompts[:512], 0))
        inds, _ = select(histories[0])
        train_rows = [r for chunk in train_batches for r in chunk]
        means = torch.stack(
            [
                h[b:c].mean(0)
                for (_, bounds, h), j in zip(train_rows, inds, strict=True)
                for _, b, c in (bounds[j],)
            ]
        )
        d = direction(means, train)
        if d.shape != (3072,):
            raise ValueError("Unexpected hidden dimension")
        del train_rows
        for split, batches in enumerate(
            (train_batches, prefix_batches(net, tokenizer, prompts[512:], 64))
        ):
            choices, strengths = select(histories[split])
            for j, rows in enumerate(batches):
                sl = slice(8 * j, 8 * j + 8)
                arm, states, changed, cost = inspect_batch(
                    net, rows, choices[sl], strengths[sl], d
                )
                for name, u in arm.items():
                    arms.setdefault(name, []).append(u)
                moved.append(changed)
                stats.append(cost)
                if split == 1 and j == 0:
                    restore, proof = replay(net, rows, histories[1], d, states)
                    flags.update(proof)
                print("completed batch", 64 * split + j, flush=True)
            if not split:
                train_batches.clear()
        shifts = torch.cat(moved)
        counts = torch.cat(stats)
        flags.update(
            {
                "lastTokenMovedAll": bool(shifts[512:].all()),
                "validRowsReduced": bool((counts[512:, 1] < counts[512:, 0]).all()),
                "paddedRowsReduced": bool(
                    counts[512:, 3].sum() < counts[512:, 2].sum()
                ),
            }
        )
        result = {k: torch.cat(v).numpy() for k, v in arms.items()}
        result.update(
            direction=d.numpy(),
            restore=restore.numpy(),
            rows=counts.numpy(),
            changed=shifts.numpy(),
        )
        return result, flags
