"""Frozen text features, using only valid causal positions of each sentence."""

from collections import Counter
from contextlib import ExitStack

import numpy as np
import torch
from torch.nn.functional import normalize


def grams(s):
    text = " ".join(s.lower().split())
    return Counter(text[i : i + w] for w in (2, 3, 4) for i in range(len(text) - w + 1))


def cosine(a, b):
    return sum(a[k] * b[k] for k in a) / max(
        1, (sum(x * x for x in a.values()) * sum(x * x for x in b.values())) ** 0.5
    )


@torch.no_grad()
def extract(net, tok, texts, device):
    seq = [tok(str(s), add_special_tokens=True).input_ids for s in texts]
    layers = net.model.language_model.layers
    blocks = (0, len(layers) // 3, 2 * len(layers) // 3)
    vectors = []
    for start in range(0, len(seq), 8):
        batch = seq[start : start + 8]
        lengths = torch.tensor([len(t) for t in batch], device=device)
        size = max(map(len, batch))
        ids = torch.tensor(
            [t + [t[-1]] * (size - len(t)) for t in batch], device=device
        )
        valid = torch.arange(size, device=device)[None, :] < lengths[:, None]
        states = []

        def pool(h, ids=ids, states=states, valid=valid, lengths=lengths):
            if h.shape[:2] != ids.shape:
                raise ValueError("Unexpected text state")
            states.append((h.float() * valid.unsqueeze(-1)).sum(1) / lengths[:, None])

        def before(module, args, kwargs, pool=pool):
            pool(args[0] if args else kwargs["hidden_states"])

        def after(module, args, result, pool=pool, states=states, lengths=lengths):
            h = result if isinstance(result, torch.Tensor) else result[0]
            pool(h)
            states.append(h[torch.arange(len(h), device=device), lengths - 1].float())

        with ExitStack() as stack:
            for j in blocks:
                stack.enter_context(
                    layers[j].register_forward_pre_hook(before, with_kwargs=True)
                )
            stack.enter_context(layers[-1].register_forward_hook(after))
            # Gemma may slice the last shared-KV layers to logits_to_keep.
            # The registered means need all token states, even at those layers.
            keep = (
                size
                if hasattr(net.model.language_model, "first_kv_shared_layer_idx")
                else 1
            )
            net(input_ids=ids, use_cache=False, logits_to_keep=keep)
        if len(states) != 5:
            raise ValueError("Incomplete feature taps")
        vectors.append(normalize(torch.stack(states, 1), dim=-1).cpu().numpy())
    return np.concatenate(vectors)


def similarities(net, tok, view, device):
    rows = np.column_stack((view["query"], view["cards"]))
    # Separate the two sites so even padding length is independent across splits.
    answer = []
    for site in ("north", "south"):
        part = rows[view["site"] == site]
        words, inv = np.unique(part.ravel(), return_inverse=True)
        vectors = extract(net, tok, words, device)
        counts = [grams(s) for s in words]
        idx = inv.reshape(part.shape)
        learned = (vectors[idx[:, 0, None]] * vectors[idx[:, 1:]]).sum(-1)
        chars = np.array(
            [[cosine(counts[i], counts[j]) for j in pair] for i, *pair in idx],
            np.float32,
        )
        answer.append(np.concatenate([learned, chars[..., None]], -1))
    return np.concatenate(answer)
