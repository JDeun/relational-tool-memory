"""LUFF signed role memory. Neither validation answers nor probe responses enter here."""

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

CONDITIONS = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])


def effects(calls):
    x = np.asarray(calls)
    if x.shape[-2:] != (2, 3) or not np.isin(x, (0, 1)).all():
        raise ValueError("Invalid intervention")
    affected = x[..., 1:] != x[..., :1]
    if not np.all(affected.sum(-1) == 1):
        raise ValueError("Need a unique causal input in each epoch")
    return np.where(affected[..., 0, 0] != affected[..., 1, 0], 1, -1)


def select(history):
    changes = effects(history["calibration"])
    if changes.ndim != 3 or changes.shape[1:] != (3, 4):
        raise ValueError("Three complete factorial blocks required")
    corr = (changes.sum(1) @ CONDITIONS) / 12.0
    if np.any(abs(corr[:, 0]) == abs(corr[:, 1])):
        raise ValueError("Unidentified setting")
    role = np.abs(corr).argmax(-1)
    return role, corr[np.arange(len(role)), role]


def reverse(history, tool):
    fresh = copy.deepcopy(history)
    for block in fresh["calibration"][tool]:
        for _, after in block:
            after[1], after[2] = after[2], after[1]
    return fresh


def isolate(prompts, history):
    index = {}
    keys = []
    for parts, (tool, front) in zip(prompts, history["slots"], strict=True):
        if len(parts) != 5 or front not in (0, 1):
            raise ValueError("Expected two isolated fields")
        pair = []
        for j in (1, 3):
            context = (parts[0], parts[j], parts[j + 1])
            pair.append(index.setdefault(context, len(index)))
        keys.append(pair)
    return list(index), np.asarray(keys, dtype=np.int64)


def arrange(prompts, history):
    role, m = select(history)
    parts, lookup = isolate(prompts, history)
    if len(parts) != 256 or lookup.shape != (512, 2) or len(role) != 8:
        raise ValueError("Unexpected LUFF panel")
    owners = np.full(len(parts), -1, dtype=np.int64)
    tool, front = np.asarray(history["slots"]).T
    if not np.isin(tool, np.arange(len(role))).all():
        raise ValueError("Unrecognized device")
    for dev, indices in zip(tool, lookup, strict=True):
        if not np.isin(owners[indices], [-1, dev]).all():
            raise ValueError("Contexts from unrelated devices cannot be shared")
        owners[indices] = dev
    markers = [set() for _ in role]
    for dev, (name, _, _) in zip(owners, parts, strict=True):
        if dev < 0:
            raise ValueError("Missing context owner")
        markers[dev].add(name)
    # One distinct localized marker in each language per device.
    if any(len(group) != 2 for group in markers) or len(set.union(*markers)) != 16:
        raise ValueError("Device markers must be distinct")
    active = (role[tool] != front).astype(int)
    chosen = lookup[np.arange(len(tool)), active]
    other = lookup[np.arange(len(tool)), 1 - active]
    return parts, owners, lookup, chosen, other, role[tool], m[tool], m[owners]


def write(x, ends, m, k, v):
    if (
        k.shape != (x.size(-1),)
        or v.shape != k.shape
        or len(ends) != len(x)
        or len(m) != len(x)
    ):
        raise ValueError("Invalid write dimensions")
    mask = torch.arange(x.size(1))[None, :] < torch.as_tensor(ends)[:, None] - 1
    strength = torch.as_tensor(m, dtype=x.dtype)[:, None]
    gate = torch.tanh(math.sqrt(k.numel()) * (F.normalize(x, dim=-1) @ k))
    return (0.5 * strength * x.norm(dim=-1) * gate * mask)[..., None] * v


def pool(x, spans):
    return torch.stack(
        [
            torch.cat((row[a:b].mean(0), row[b - 1]))
            for row, (a, b) in zip(x, spans, strict=True)
        ]
    )


def suffix(net, x, delta=None):
    edited = x if delta is None else x + delta
    h3 = net.layer(edited, 3)
    return edited, h3, net.layer(h3, 4)


def prepare(net, tokenizer, pieces):
    ids = []
    offsets = []
    spans = []
    bags = []
    for fields in pieces:
        marker, header, body = [
            tokenizer.encode(s, add_special_tokens=False).ids for s in fields
        ]
        if not marker or not header or not body:
            raise ValueError("Empty segment")
        ids.append(torch.tensor([1] + marker + header + body))
        offsets.append(len(marker) + 1)
        spans.append((len(header), len(header) + len(body)))
        bags.append(torch.bincount(torch.tensor(body) % 1024, minlength=1024).float())
    batch = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)
    h = net.w["model.embed_tokens.weight"][batch]
    for j in range(3):
        h = net.layer(h, j)
    reduced = [
        row[offset : offset + end]
        for row, offset, (_, end) in zip(h, offsets, spans, strict=True)
    ]
    prefix = torch.nn.utils.rnn.pad_sequence(reduced, batch_first=True)
    plain = suffix(net, prefix)[-1]
    counts = torch.tensor(
        [
            [len(row), batch.shape[1], b, prefix.shape[1]]
            for row, (_, b) in zip(ids, spans, strict=True)
        ]
    )
    return prefix, spans, plain, torch.stack(bags), counts


def learn(batches, chosen, m, training):
    y = effects(training["calls"])
    if y.shape != m.shape or y.ndim != 1 or len(chosen) != len(y):
        raise ValueError("Training-only observations required")
    positive = torch.as_tensor(y * np.sign(m) > 0)
    if bool(positive.all()) or not bool(positive.any()):
        raise ValueError("Missing training pole")

    def contrast(index):
        features = torch.cat([pool(batch[index], batch[1]) for batch in batches])
        data = F.normalize(features[chosen, : features.shape[1] // 2].double(), dim=-1)
        return data[positive].mean(0) - data[~positive].mean(0)

    k = contrast(0)
    v = contrast(2)
    if k.norm() < 1e-10:
        raise ValueError("Degenerate key")
    k = F.normalize(k, dim=0)
    v = v - (v @ k) * k
    if v.norm() < 1e-10:
        raise ValueError("Degenerate value")
    return k.float(), F.normalize(v, dim=0).float()


def shifted(net, batch, weights, k, v):
    x, spans, plain, *_ = batch
    ends = [b for _, b in spans]
    delta = write(x, ends, weights, k, v)
    states = suffix(net, x, delta)
    rows = torch.arange(len(x))
    idx = torch.tensor(ends) - 1
    if not torch.equal(states[0][rows, idx], x[rows, idx]):
        raise ArithmeticError("Last position changed at write site")
    moved = (states[-1][rows, idx] != plain[rows, idx]).any(-1)
    return states, pool(states[-1], spans), pool(plain + delta, spans), moved


def identical(a, b):
    return all(
        x.numpy().tobytes() == y.numpy().tobytes() for x, y in zip(a, b, strict=True)
    )


def audit(net, batch, owners, histories, k, v, traces):
    paths = []
    scores = []
    for h in histories:
        strength = select(h)[1][owners]
        states, vec, _, _ = shifted(net, batch, strength, k, v)
        paths.append(states)
        scores.append(vec)
    flags = {
        "baselineStates": identical(paths[0], traces[0]),
        "oppositeStates": identical(paths[1], traces[1]),
        "restoredStates": identical(paths[0], paths[2]),
        "reappliedStates": identical(paths[1], paths[3]),
        "correctionStatesChanged": all(
            not torch.equal(x, y) for x, y in zip(paths[0], paths[1], strict=True)
        ),
    }
    return torch.stack(scores), flags


def controls(net, tokenizer):
    texts = (
        "How many sides does a square have?",
        "What color is snow?",
        "하루는 몇 시간인가요?",
        "가을 다음 계절은 무엇인가요?",
    )
    ids = [
        torch.tensor([1] + tokenizer.encode(x, add_special_tokens=False).ids)
        for x in texts
    ]
    padded = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)
    h = net.w["model.embed_tokens.weight"][padded]
    for j in range(3):
        h = net.layer(h, j)
    return torch.equal(suffix(net, h, None)[-1], net.layer(net.layer(h, 3), 4))


def collect(net, batches, layout, history, k, v, validation):
    _, owners, lookup, chosen, other, role, weights, strength = layout
    plain = []
    direct = []
    lexical = []
    interventions = []
    output = []
    costs = []
    replay = {}
    changed = []
    checks = {}
    if validation:
        original = history
        opposite = history
        for tool in range(8):
            opposite = reverse(opposite, tool)
        altered = reverse(history, 0)
        alt = select(altered)[1]
        histories = (original, opposite, original, opposite)
    for j, batch in enumerate(batches):
        x, spans, h4, bag, cost = batch
        rows = slice(j * 8, (j + 1) * 8)
        lexical.append(bag)
        costs.append(cost)
        plain.append(pool(h4, spans))
        direct.append(pool(x, spans))
        pair = [
            shifted(net, batch, factor * strength[rows], k, v) for factor in (1, -1)
        ]
        changed.append(pair[0][3])
        interventions.append(torch.stack([p[1] for p in pair]))
        output.append(torch.stack([p[2] for p in pair]))
        if validation:
            local = owners[rows]
            if (local == 0).any():
                mixed = shifted(net, batch, alt[local], k, v)[0]
                for i, dev in enumerate(local):
                    expected = pair[int(dev == 0)][0]
                    if not all(
                        torch.equal(a[i], b[i])
                        for a, b in zip(mixed, expected, strict=True)
                    ):
                        raise ArithmeticError("Cross-device interference")
            if j in chosen[:8] // 8:
                replay[j], flags = audit(
                    net, batch, local, histories, k, v, [p[0] for p in pair]
                )
                for name, result in flags.items():
                    checks[name] = checks.get(name, True) and result
        print("completed batch", 32 * int(validation) + j, flush=True)
    raw = torch.cat(plain)
    act = torch.cat(interventions, dim=1)
    result = {
        "front": raw[lookup[:, 0]],
        "back": raw[lookup[:, 1]],
        "zero": raw[chosen],
        "internal": act[:, chosen],
        "inverted": act[:, other],
        "output": torch.cat(output, dim=1)[:, chosen],
        "direct2": torch.cat(direct)[chosen],
        "lexical": torch.cat(lexical)[chosen],
        "role": torch.as_tensor(role),
        "m": torch.as_tensor(weights),
        "rows": torch.cat(costs),
        "lookup": torch.as_tensor(lookup),
    }
    if validation:
        checks["otherToolsSame"] = bool(
            np.array_equal(alt[owners[owners != 0]], strength[owners != 0])
        )
        result["restore"] = torch.stack(
            [replay[i // 8][:, i % 8] for i in chosen[:8]], 1
        )
        checks["lastTokenMovedAll"] = bool(torch.cat(changed)[chosen].all())
    return result, checks


@torch.inference_mode()
def capture(checkpoint, prompts, histories, train):
    from rtm_repair_memodaydory_duet_capture import load_native
    from tokenizers import Tokenizer

    if len(prompts) != 1024 or len(histories) != 2:
        raise ValueError("Expected two separate panels")
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    net = load_native(checkpoint, prefill=True)
    checks = {"generalIdentity": controls(net, tokenizer)}
    splits = []
    for s, history in enumerate(histories):
        layout = arrange(prompts[s * 512 : (s + 1) * 512], history)
        batches = []
        for j in range(32):
            batches.append(prepare(net, tokenizer, layout[0][8 * j : 8 * j + 8]))
            print("completed prefix", 32 * s + j, flush=True)
        if s == 0:
            k, v = learn(batches, layout[3], layout[6], train)
        panel, audit_flags = collect(net, batches, layout, history, k, v, bool(s))
        splits.append(panel)
        checks.update(audit_flags)
    result = {}
    for key in splits[0]:
        axis = 1 if key in ("internal", "inverted", "output") else 0
        result[key] = torch.cat([row[key] for row in splits], dim=axis).numpy()
    result.update(key=k.numpy(), value=v.numpy(), restore=splits[1]["restore"].numpy())
    return result, checks
