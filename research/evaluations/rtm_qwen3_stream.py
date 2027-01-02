"""Stream the local GGUF one block at a time and expose the final attention residual.

No network access, serving process, downloaded model or cached evaluation states.
The Transformers Qwen3 implementation runs in float32 after GGUF dequantization.
"""

import hashlib
from pathlib import Path

import gguf
import numpy as np
import torch
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config,
    Qwen3DecoderLayer,
    Qwen3RotaryEmbedding,
)

DIGEST = {
    "06": "7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa",
    "17": "3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6",
}
NAMES = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    **{"attn_" + k: "self_attn." + k + "_proj" for k in "qkv"},
    "attn_output": "self_attn.o_proj",
    "attn_k_norm": "self_attn.k_norm",
    "attn_q_norm": "self_attn.q_norm",
    **{"ffn_" + k: "mlp." + k + "_proj" for k in ("gate", "down", "up")},
}


def load(tag, path=None):
    f = (
        Path(path)
        if path
        else Path.home() / ".ollama" / "models" / "blobs" / ("sha256-" + DIGEST[tag])
    )
    with f.open("rb") as inp:
        assert hashlib.file_digest(inp, "sha256").hexdigest() == DIGEST[tag]
    reader = gguf.GGUFReader(f)
    assert reader.fields["general.architecture"].contents() == "qwen3"

    def get(k):
        return reader.fields["qwen3." + k].contents()

    c = Qwen3Config(
        hidden_size=get("embedding_length"),
        num_hidden_layers=get("block_count"),
        intermediate_size=get("feed_forward_length"),
        num_attention_heads=get("attention.head_count"),
        num_key_value_heads=get("attention.head_count_kv"),
        head_dim=get("attention.key_length"),
        max_position_embeddings=get("context_length"),
        rms_norm_eps=get("attention.layer_norm_rms_epsilon"),
        rope_parameters={"rope_type": "default", "rope_theta": get("rope.freq_base")},
    )
    c._attn_implementation = "sdpa"
    assert c.num_hidden_layers == 28 and c.rope_parameters["rope_theta"] == 1000000.0
    vocab = {
        s: i for i, s in enumerate(reader.fields["tokenizer.ggml.tokens"].contents())
    }
    merges = [
        tuple(r.split(" ")) for r in reader.fields["tokenizer.ggml.merges"].contents()
    ]
    tok = Qwen2Tokenizer(
        vocab=vocab,
        merges=merges,
        eos_token="<|im_end|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    tok.add_tokens(["<think>", "</think>"])
    assert tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False) == [
        151667,
        271,
        151668,
        271,
    ]
    assert tok.encode("<|im_start|>user<|im_end|>", add_special_tokens=False) == [
        151644,
        872,
        151645,
    ]
    assert all(
        tok.encode(ch, add_special_tokens=False) == [i + 32]
        for i, ch in enumerate("ABCDE")
    )
    tensors = {t.name: t for t in reader.tensors}
    assert len(tensors) == 311
    return c, tok, tensors


def weight(t, indices=None):
    mat = t.data if indices is None else t.data[indices]
    return torch.from_numpy(
        np.array(gguf.dequantize(mat, t.tensor_type), dtype=np.float32, copy=True)
    )


def block(c, tensors, i):
    with torch.device("meta"):
        b = Qwen3DecoderLayer(c, i)
    w = {
        v + ".weight": weight(tensors[f"blk.{i}.{k}.weight"]) for k, v in NAMES.items()
    }
    b.load_state_dict(w, strict=True, assign=True)
    return b.eval().requires_grad_(False)


def prompt(s):
    return (
        "<|im_start|>user\n"
        + s
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def prefix_batches(tok, tensors, texts, batch):
    seq = [tok.encode(prompt(s), add_special_tokens=False) for s in texts]
    order = sorted(range(len(seq)), key=lambda i: len(seq[i]))
    ids, back = np.unique([v for s in seq for v in s], return_inverse=True)
    table = weight(tensors["token_embd.weight"], ids)
    positions = np.cumsum([0] + [len(v) for v in seq])
    parts = []
    for j in range(0, len(order), batch):
        which = order[j : j + batch]
        lengths = [len(seq[i]) for i in which]
        x = torch.zeros(len(which), max(lengths), table.size(1))
        for k, i in enumerate(which):
            x[k, : lengths[k]] = table[back[positions[i] : positions[i + 1]]]
        parts.append((which, torch.tensor(lengths) - 1, x))
    return parts, [len(s) for s in seq]


@torch.no_grad()
def forward(model, texts, batch=8, progress=None):
    c, tok, tensors = model
    parts, lengths = prefix_batches(tok, tensors, texts, batch)
    rotary = Qwen3RotaryEmbedding(c)
    answer = torch.empty(len(texts), c.hidden_size)
    for i in range(c.num_hidden_layers):
        layer = block(c, tensors, i)
        for j, (which, ends, x) in enumerate(parts):
            pos = torch.arange(x.size(1))[None]
            rot = rotary(x, pos)
            if i == c.num_hidden_layers - 1:
                # Right padding follows every selected row. Causal SDPA cannot attend to it.
                out = layer.self_attn(
                    layer.input_layernorm(x),
                    position_embeddings=rot,
                    attention_mask=None,
                )[0]
                answer[which] = (x + out)[torch.arange(len(which)), ends]
            else:
                parts[j] = (
                    which,
                    ends,
                    layer(
                        x,
                        position_embeddings=rot,
                        attention_mask=None,
                        position_ids=pos,
                        use_cache=False,
                    ),
                )
        if progress:
            progress(i)
    proj = weight(tensors["output.weight"], np.arange(32, 37))
    norm = weight(tensors["output_norm.weight"])
    return answer, layer, proj, norm, lengths


def finish(x, layer):
    return x + layer.mlp(layer.post_attention_layernorm(x))


def output(x, proj, norm):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), norm, 1.0e-6) @ proj.T
