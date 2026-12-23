"""Final-query-only native keys. Earlier tokens and shared caches stay untouched."""

import math
import sys
from contextlib import contextmanager
from unittest.mock import patch

import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memomatrix_tail import MultiTail


def append_last(original, module, q, k, v, mask, keys, values, **kwargs):
    """Independent full-pass implementation: extend only the final query."""
    if keys.shape != values.shape or keys.shape != (len(k), k.size(1), 2, k.size(-1)):
        raise ValueError("Expected two keys and values per KV group")
    out, prior = original(module, q, k, v, mask, **kwargs)
    last = q[:, :, -1:]
    scores = (
        last
        @ k.repeat_interleave(q.size(1) // k.size(1), dim=1).transpose(-1, -2)
        * kwargs["scaling"]
    )
    bias = torch.zeros_like(scores)
    if mask is not None:
        bias = bias + mask[..., -1:, :]
    logz = torch.logsumexp(scores + bias, dim=-1, keepdim=True)
    extended = torch.cat([bias, (logz - math.log(2)).expand(-1, -1, -1, 2)], dim=-1)
    edited, weights = original(
        module,
        last,
        torch.cat([k, keys], dim=2),
        torch.cat([v, values], dim=2),
        extended,
        **kwargs,
    )
    # Native earlier queries were never given access to either memory.
    older = torch.nn.functional.pad(prior[:, :, :-1], (0, 2))
    return (
        torch.cat([out[:, :-1], edited], 1),
        torch.cat([older, weights], 2),
    ), weights[:, :, 0, -2:]


class KeyTail(MultiTail):
    def __init__(self, net, ids):
        super().__init__(net, ids[:4])
        self.attn = self.block.self_attn
        self.module = sys.modules[type(self.attn).__module__]
        if len(set(ids)) != 8 or self.attn.config._attn_implementation != "eager":
            raise ValueError("Need eager attention and eight answer tokens")
        self.ids = torch.as_tensor(ids, device=self.weight.device)
        self.weight = self.head.weight.detach().index_select(0, self.ids)
        if self.head.bias is not None:
            self.bias = self.head.bias.detach().index_select(0, self.ids)
        self.scale = float(self.attn.scaling)
        self.dim = self.attn.head_dim

    @contextmanager
    def intercept(self, callback):
        original = self.module.eager_attention_forward
        calls = 0

        def wrapper(module, q, k, v, mask, *args, **kwargs):
            nonlocal calls
            if module is not self.attn:
                return original(module, q, k, v, mask, *args, **kwargs)
            calls += 1
            if (
                args
                or kwargs.get("softcap") is not None
                or kwargs.get("dropout", 0) != 0
                or kwargs["scaling"] != self.scale
            ):
                raise ValueError("Unexpected final attention convention")
            return callback(original, module, q, k, v, mask, **kwargs)

        with patch.object(self.module, "eager_attention_forward", wrapper):
            yield
        if calls != 1:
            raise RuntimeError("Expected exactly one last-layer attention call")

    @torch.no_grad()
    def collect(self, x):
        recorded = {}

        def project(module, args, out):
            if not self.gemma:
                gate = out[:, -1].reshape(len(x), -1, 2 * self.dim)[:, :, self.dim :]
                recorded["qgate"] = gate.sigmoid().flatten(1).clone()

        def observe(original, module, q, k, v, mask, **kwargs):
            if (
                k.shape != v.shape
                or k.size(2) != x.size(1)
                or q.size(1) % k.size(1)
                or q.size(-1) != self.dim
            ):
                raise ValueError("Unexpected key sharing")
            self.groups = k.size(1)
            self.heads = q.size(1)
            out, weights = original(module, q, k, v, mask, **kwargs)
            recorded["query"] = q[:, :, -1].flatten(1).clone()
            recorded["attended"] = out[:, -1].flatten(1).clone()
            if self.gemma:
                recorded["qgate"] = torch.ones_like(recorded["attended"])
            return out, weights

        with self.attn.q_proj.register_forward_hook(project), self.intercept(observe):
            rec = super().collect(x)
        return {**rec, **recorded}

    def projected(self, rec, flat):
        z = self.attn.o_proj((flat * rec["qgate"])[:, None])[:, 0]
        if self.gemma:
            z = self.block.post_attention_layernorm(z)
        return z

    @torch.no_grad()
    def actual(self, lines, prompt, keys, values):
        logits = self.weight.new_empty(len(prompt), 8)
        mass = self.weight.new_empty(len(prompt), self.heads, 2)

        def inject(original, module, q, k, v, mask, **kwargs):
            output, weights = append_last(
                original, module, q, k, v, mask, keys[rows], values[rows], **kwargs
            )
            mass[rows] = weights
            return output

        for rows, tokens in live._batches(
            [lines[i] for i in prompt.tolist()], prompt.device
        ):
            with self.intercept(inject):
                logits[rows] = self._forward(tokens)
        return logits, mass


@torch.no_grad()
def general(tail, tok, texts, device, base, forced):
    rec, _ = live.collect(tail, tok, texts, device)
    result = torch.empty(120, 4, device=device, dtype=torch.float64)
    for start in range(0, 120, 8):
        r = slice(start, start + 8)
        a = live._full(tail, base["final"][r])
        b = live._full(tail, rec["final"][r])
        d = (a - b).abs().amax(-1)
        x = a.double().log_softmax(-1)
        y = live._full(tail, forced[r]).double().log_softmax(-1)
        result[r] = torch.stack(
            [d, (x.exp() * (x - y)).sum(-1), x.argmax(-1), y.argmax(-1)], dim=1
        )
    if result[:, 1].min() < -1e-10:
        raise ValueError("Invalid KL")
    result[:, 1].clamp_min_(0)
    return result.cpu().numpy()
