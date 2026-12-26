"""Reuse each stored-code prefix across its four causal suffixes, in display order."""

from itertools import combinations

import numpy as np
import rtm_prefix_cache as cache
import torch


def _groups(text):
    displays = np.asarray(text["table"])
    if displays.shape != (224,) or len(set(displays)) != 224:
        raise ValueError("Expected 224 distinct table displays")
    prompts = set(map(str, text["prompts"]))
    if len(prompts) != 112:
        raise ValueError("Expected 112 distinct query strings")
    groups = {}
    for i, display in enumerate(displays):
        # The diagnostic itself and the question can each contain newlines.
        # Match the entire supplied question, not a fixed line or a split field.
        matches = [s for s in prompts if display.endswith("\n" + s)]
        if len(matches) != 1 or not matches[0].startswith("Problem: "):
            raise ValueError("Missing or ambiguous table boundary")
        query = matches[0]
        prefix = str(display[: -len(query)])
        if not prefix.startswith("Stored codes:\nA = ") or "\nB = " not in prefix:
            raise ValueError("Invalid stored-code table")
        groups.setdefault(prefix, []).append((i, query))
    if len(groups) != 56 or any(len(rows) != 4 for rows in groups.values()):
        raise ValueError("Expected four questions for each of 56 prefixes")
    return groups


def _check_unchanged(original, snapshot, n):
    current = cache.tensors(original)
    if (
        original.get_seq_length() != n
        or current.keys() != snapshot.keys()
        or any(not torch.equal(v, snapshot[k]) for k, v in current.items())
    ):
        raise ValueError("Original prefix was modified by a continuation")


def _batch(net, source, suffixes, labels, pad):
    branch = cache.clone(source)
    branch.reorder_cache(torch.zeros(4, dtype=torch.long))
    if any(t.shape[0] != 4 for t in cache.tensors(branch).values()):
        raise ValueError("Cache did not expand to four continuations")
    ends = torch.tensor([s.shape[1] - 1 for s in suffixes], dtype=torch.long)
    keep, inverse = torch.unique(ends, sorted=True, return_inverse=True)
    ids = torch.nn.utils.rnn.pad_sequence(
        [s[0] for s in suffixes], batch_first=True, padding_value=pad
    )
    # Every scored token precedes all padding in its own row. Never reuse these
    # terminal states for a later request: their right padding is not masked.
    result = net(
        input_ids=ids, past_key_values=branch, use_cache=True, logits_to_keep=keep
    )
    if result.logits.shape[:2] != (4, len(keep)):
        raise ValueError("Model ignored the requested causal logit positions")
    logits = result.logits[torch.arange(4), inverse][:, labels].detach().cpu().numpy()
    if logits.shape != (4, 2) or not np.isfinite(logits).all():
        raise ArithmeticError("Expected two finite label logits per suffix")
    final = result.past_key_values
    if final.get_seq_length() != source.get_seq_length() + ids.shape[1]:
        raise ValueError("Incomplete batched suffix cache")
    for key, old in cache.tensors(source).items():
        if key[1] in ("keys", "values"):
            current = getattr(final.layers[key[0]], key[1])
            if not torch.equal(
                current[..., : old.shape[-2], :], old.expand(4, -1, -1, -1)
            ):
                raise ValueError("Modified prefix in the expanded attention cache")
    sizes = [t.numel() * t.element_size() for t in cache.tensors(final).values()]
    return (
        logits,
        ids.numel() - sum(s.numel() for s in suffixes),
        sum(sizes),
        max(sizes),
    )


def _audit(net, source, suffixes, full, labels, batch):
    values = {"batch": batch}
    values["full"] = np.stack([cache.step(net, seq, labels)[0] for seq in full])
    values["single"] = np.stack(
        [
            cache.step(net, seq, labels, cache.clone(source), save=True)[0]
            for seq in suffixes
        ]
    )
    errors = {}
    for a, b in combinations(values, 2):
        left, right = values[a], values[b]
        err = float(np.max(abs(left - right)))
        if not err <= 0.001 or not np.array_equal(left.argmax(1), right.argmax(1)):
            raise ArithmeticError(
                f"Incompatible causal table logits {a}/{b}, max error {err}"
            )
        errors[f"{a}_{b}"] = err
    return errors


@torch.no_grad()
def table(net, tok, name, text, labels):
    """Return two logits and the unpadded full-token length for each original display."""
    if name not in ("qwen", "gemma"):
        raise ValueError("Unknown cache architecture")
    groups = _groups(text)
    layers = net.model.language_model.layers
    logits = np.empty((224, 2), dtype=np.float64)
    lengths = np.empty(224, dtype=np.int64)
    pad = getattr(tok, "pad_token_id", None)
    if pad is None:
        raise ValueError("An explicit padding token is required for batched suffixes")
    prefix_tokens = suffix_tokens = padding = max_prefix = max_batch = max_tensor = 0
    for number, (prefix, rows) in enumerate(groups.items(), 1):
        prefixes, suffixes, full = zip(
            *(cache.split(tok, prefix, question) for _, question in rows), strict=True
        )
        ids = prefixes[0]
        if any(not torch.equal(ids, other) for other in prefixes[1:]):
            raise ValueError("Unstable prefix tokenization")
        source = cache.step(net, ids, labels, save=True)[2]
        sizes = cache.inspect(source, ids.shape[1], name, layers)
        max_prefix = max(max_prefix, int(sizes[:, 2:].sum()))
        snapshot = {k: t.clone() for k, t in cache.tensors(source).items()}
        batch, extra, size, largest = _batch(net, source, suffixes, labels, pad)
        if number == 1:
            audit = _audit(net, source, suffixes, full, labels, batch)
        _check_unchanged(source, snapshot, ids.shape[1])
        del source, snapshot
        indices = [i for i, _ in rows]
        logits[indices] = batch
        lengths[indices] = [s.numel() for s in full]
        prefix_tokens += ids.numel()
        suffix_tokens += sum(s.numel() for s in suffixes)
        padding += extra
        max_batch = max(max_batch, size)
        max_tensor = max(max_tensor, largest)
        if number % 4 == 0:
            print("tables", number, flush=True)
    original = int(lengths.sum())
    if original != 4 * prefix_tokens + suffix_tokens:
        raise ArithmeticError("Prefix token accounting mismatch")
    return (
        logits,
        lengths,
        {
            "groups": len(groups),
            "originalTokens": original,
            "prefixTokens": prefix_tokens,
            "suffixTokens": suffix_tokens,
            "reusedTokens": original - prefix_tokens - suffix_tokens,
            "paddingTokens": padding,
            "cachedTokens": prefix_tokens + suffix_tokens + padding,
            "maxPrefixBytes": max_prefix,
            "maxBatchCacheBytes": max_batch,
            "maxCacheTensorBytes": max_tensor,
            "firstGroupErrors": audit,
            "maxError": max(audit.values()),
        },
    )
