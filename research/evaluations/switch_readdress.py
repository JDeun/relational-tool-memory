"""Diagnose memory addressing with held relation vectors and no training."""

import gc
import hashlib
import json
import lzma
import sys
from types import SimpleNamespace

import numpy as np
import torch
from switch_keys import fit_keys
from switch_qwen import PROMPTS, Reader, common_position, stream
from switch_slots import ALT, Centered, Qwen3RotaryEmbedding, Slots
from switch_trial import decode, native
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv
from verify_switch import DIR

OTHER = [
    f"Memory log. The {c} connection will carry a 512-byte packet {n} times. Compress each independently. Is the one-off cost of a 1024-byte dictionary justified? Respond A for yes or B for no."
    for c in ("red", "blue")
    for n in (8, 16, 32, 64)
]
KOREAN = [
    f"Memory log. {c} 채널에서 512바이트 본문을 매번 독립적으로 압축해 {n}번 전송합니다. 1024바이트 사전을 한 번 보내면 총 전송량이 줄어드나요? 줄면 A, 아니면 B로 답하세요."
    for c in ("빨간색", "파란색")
    for n in (8, 16, 32, 64)
]
FORMS = {"original": PROMPTS, "alternate": ALT, "other": OTHER, "korean": KOREAN}


@torch.no_grad()
def views(tag):
    c, tok, tensors = stream.load(tag)
    anchors = common_position(tok)
    parts, lengths = stream.prefix_batches(tok, tensors, [*PROMPTS, *ALT], 4)
    more, extras = stream.prefix_batches(tok, tensors, [*OTHER, *KOREAN], 4)
    parts.extend(([16 + i for i in idx], ends, x) for idx, ends, x in more)
    lengths.extend(extras)
    rotary = Qwen3RotaryEmbedding(c)
    for i in range(c.num_hidden_layers - 1):
        layer = stream.block(c, tensors, i)
        for j, (which, ends, x) in enumerate(parts):
            p = torch.arange(x.size(1))[None]
            parts[j] = (
                which,
                ends,
                layer(
                    x,
                    position_embeddings=rotary(x, p),
                    attention_mask=None,
                    position_ids=p,
                    use_cache=False,
                ),
            )
        del layer
    layer = stream.block(c, tensors, c.num_hidden_layers - 1)
    proj = stream.weight(tensors["output.weight"], [32, 33])
    norm = stream.weight(tensors["output_norm.weight"])
    del tensors, tok
    gc.collect()
    allres = torch.zeros((len(lengths), max(lengths), c.hidden_size))
    for which, _, x in parts:
        allres[which, : x.size(1)] = x
    out = {}
    for i, form in enumerate(FORMS):
        lens = torch.tensor(lengths[8 * i : 8 * i + 8])
        x = allres[8 * i : 8 * i + 8, : int(lens.max())]
        p = torch.arange(x.size(1))[None]
        out[form] = Reader(
            layer, x, lens - 1, rotary(x, p), anchors if not i else 3, proj, norm
        )
    return out, lengths


def address(old):
    # Only keys change. The old value basis is shared by identity.
    a = old.layer.self_attn
    n, s, _ = old.pre.shape
    q = a.q_norm(a.q_proj(old.pre).view(n, s, -1, a.head_dim)).transpose(1, 2)
    k = a.k_norm(a.k_proj(old.pre).view(n, s, -1, a.head_dim)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *old.rot)
    q = q[torch.arange(n), :, old.ends, :]
    scores = (
        torch.einsum("bhd,bhsd->bhs", q, repeat_kv(k, a.num_key_value_groups))
        * a.scaling
    )
    scores.masked_fill_(
        torch.arange(s)[None, None, :] > old.ends[:, None, None], -torch.inf
    )
    return torch.tensor(
        fit_keys(
            q.numpy(), scores.logsumexp(-1).numpy(), a.num_key_value_groups, a.scaling
        ),
        dtype=torch.float32,
    )


def routes(old, original):
    keys = address(old)
    for name, k in (
        ("frozen", original.keys),
        ("remap", keys),
        ("wrong", keys[:, [2, 3, 0, 1]]),
    ):
        r = Slots(old, SimpleNamespace(keys=k, basis=original.basis))
        assert r.basis is original.basis
        yield name, r


def compare(old, original, suites):
    results = {}
    for name, r in routes(old, original):
        info = {"attention": r.info, "out": {}}
        for suite, (z, q) in suites.items():
            reader = Centered(r)
            actual = decode(reader, z, q, hook=True)
            factored = decode(reader, z, q)
            info["out"][suite] = {
                "native": actual,
                "max_error": float(np.abs(factored - actual).max()),
                "disagree": int(((factored > 0) != (actual > 0)).sum()),
            }
        results[name] = info
    return results


def main(tag):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    raw = (DIR / f"slots{tag}.json.xz").read_bytes()
    data = json.loads(lzma.decompress(raw))
    assert data["reader"]["sha256"] == stream.DIGEST[tag]
    suites = {}
    for s in ("a", "b"):
        # Only the unedited write and the two request types enter the forward pass.
        z = np.array(data[s]["results"]["inside"]["memory"])
        q = np.repeat(np.array(data[s]["held"]["q"])[:, None, :], 4, axis=1)
        suites[s] = (z, q)
    del data
    cache, lengths = views(tag)
    original = Slots(cache["original"])
    out = {"tag": tag, "source": hashlib.sha256(raw).hexdigest(), "lengths": lengths}
    for form, r in cache.items():
        out[form] = compare(r, original, suites)
    print(json.dumps(out, default=native, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1])
