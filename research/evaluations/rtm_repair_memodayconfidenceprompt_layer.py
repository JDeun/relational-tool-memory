"""Read a single bilingual query from strings through the layer-17 answer state."""

import torch
from rtm_repair_memodayconfidencecost_layer import _head

ARMS = ("product", "sparse", "direct", "post", "hz", "softX", "softHz", "pairedX")
IDS = (0, 0, 3, 4, 5, 6, 8, 3)


class _Captured(Exception):
    """Stop the backbone before applying the layer-17 feed-forward norm."""


def _answers(net, norm, tokens, lengths, gemma):
    answers = []

    def stop(module, args):
        state = args[0]
        if state.shape[:2] != tokens.shape or state.dtype != torch.float32:
            raise ValueError("Expected FP32 states for every prompt position")
        answers.append(torch.stack([state[i, n - 1] for i, n in enumerate(lengths)]))
        raise _Captured

    with norm.register_forward_pre_hook(stop):
        try:
            net(input_ids=tokens, use_cache=False, logits_to_keep=0 if gemma else 1)
        except _Captured:
            pass
    if len(answers) != 1:
        raise ValueError("Missing layer-17 answer states")
    return answers[0]


def prepare(net, tok, heads, gemma):
    """Keep only model references and frozen heads between independent calls."""
    block = net.model.language_model.layers[16]
    norm = block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
    post = block.post_feedforward_layernorm if gemma else torch.nn.Identity()
    mlp = block.mlp
    device = next(mlp.parameters()).device
    width = heads["shared_w"].shape[-1]
    coeff = {
        key: _head(heads, key, width, device) for key in ("shared", "direct", "post")
    }

    def run(arm, lang, question, reports, side, level):
        if (
            not 0 <= arm < len(ARMS)
            or lang not in (0, 1)
            or len(reports) != 2
            or side not in (0, 1)
            or level not in range(4, 9)
        ):
            raise ValueError("Invalid route or source metadata")
        name = ARMS[arm]
        if name == "sparse":
            name = "hz" if level == 8 else "product"
        sources = (reports[side],) if name in ("direct", "post", "hz") else reports
        rows = []
        for report in sources:
            text = (
                f"질문: {question}\n보고: {report}\n답:"
                if lang
                else f"Question: {question}\nReport: {report}\nAnswer:"
            )
            rows.append(tok(text, add_special_tokens=True).input_ids)
        lengths = [len(row) for row in rows]
        padded = max(lengths)
        # Match the capture panel's right padding and retain the true answer positions.
        tokens = torch.tensor(
            [row + [row[-1]] * (padded - len(row)) for row in rows],
            dtype=torch.long,
            device=device,
        )
        x = _answers(net, norm, tokens, lengths, gemma)
        p = (8 - level if side else level) / 8

        def blend(pair):
            return p * pair[0] + (1 - p) * pair[1]

        def read(state, key):
            w, b, _ = coeff[key]
            return (state * w[lang]).sum(-1) + b[lang]

        if name == "product":
            h = norm(x)
            gate = blend(mlp.act_fn(mlp.gate_proj(h)))
            up = blend(mlp.up_proj(h))
            state = blend(x) + post(mlp.down_proj((gate * up)[None]))
            score = read(state, "shared")[0]
        elif name in ("direct", "pairedX"):
            selected = side if name == "pairedX" else 0
            score = read(x[selected : selected + 1], "direct")[0]
        elif name == "softX":
            score = blend(read(x, "direct"))
        else:
            z = x + post(mlp(norm(x)))
            scores = read(z, "post" if name == "post" else "shared")
            score = blend(scores) if name == "softHz" else scores[0]
        return score, len(rows), sum(lengths), tokens.numel()

    return run
