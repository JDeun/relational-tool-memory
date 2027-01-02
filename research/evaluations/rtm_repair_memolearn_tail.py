"""Replay a frozen dense decoder tail and test a last-token edit in a full pass."""

from contextlib import ExitStack

import torch
from torch.nn.functional import linear


class Tail:
    """Freeze a Qwen3.5 or Gemma4 backbone. Only replay inputs carry gradients."""

    def __init__(self, net, ids):
        text = net.model.language_model
        block, head = text.layers[-1], net.lm_head
        self.gemma = hasattr(block, "pre_feedforward_layernorm")
        if getattr(block, "enable_moe_block", False) or hasattr(block.mlp, "experts"):
            raise ValueError("A dense final MLP is required")
        self.before = (
            block.pre_feedforward_layernorm
            if self.gemma
            else block.post_attention_layernorm
        )
        self.aux_width = (
            int(block.hidden_size_per_layer_input or 0) if self.gemma else 0
        )
        self.cap = getattr(text.config, "final_logit_softcapping", None)
        vocab, self.width = head.weight.shape
        ids = torch.as_tensor(ids)
        if (
            ids.shape != (2,)
            or ids.dtype not in (torch.int32, torch.int64)
            or ids[0] == ids[1]
            or not ((ids >= 0) & (ids < vocab)).all()
        ):
            raise ValueError("Expected two distinct output token IDs")
        self.net = net.eval().requires_grad_(False)
        self.block, self.norm, self.head = block, text.norm, head
        self.ids = ids.to(device=head.weight.device, dtype=torch.long).clone()
        self.weight = head.weight.detach().index_select(0, self.ids)
        self.bias = (
            head.bias.detach().index_select(0, self.ids)
            if head.bias is not None
            else None
        )

    def _guard(self):
        for module in (self.block, self.before, self.block.mlp, self.norm, self.head):
            if module._forward_pre_hooks or module._forward_hooks:
                raise ValueError("Unexpected hook on the frozen decoder tail")

    def _forward(self, x):
        if x.ndim != 2 or not all(x.shape) or x.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected a nonempty batch of token IDs")
        logits = self.net(input_ids=x, use_cache=False, logits_to_keep=1).logits
        if logits.shape != (len(x), 1, self.head.weight.shape[0]):
            raise ValueError("Expected only the last token's logits")
        return logits[:, -1].index_select(-1, self.ids)

    @torch.no_grad()
    def collect(self, x):
        """Capture native device states, including the residual before MLP normalization."""
        self._guard()
        saved = {}
        # Gemma KV sharing may retain just the final query for logits_to_keep=1.
        lengths = {x.shape[1], 1} if self.gemma else {x.shape[1]}

        def record(key, value, width):
            allowed = {1} if key == "final" else lengths
            if (
                key in saved
                or not isinstance(value, torch.Tensor)
                or value.ndim != 3
                or value.shape[1] not in allowed
                or value.shape != (len(x), value.shape[1], width)
            ):
                raise ValueError(f"Repeated or malformed {key} state")
            if key != "final":
                lengths.intersection_update({value.shape[1]})
            saved[key] = value[:, -1].detach().clone()

        def capture(key):
            def hook(module, args):
                record(key, args[0], self.width)

            return hook

        def auxiliary(module, args, kwargs):
            value = args[1] if len(args) > 1 else kwargs.get("per_layer_input")
            record("aux", value, self.aux_width)

        with ExitStack() as stack:
            for module, key in (
                (self.before, "skip"),
                (self.block.mlp, "h"),
                (self.head, "final"),
            ):
                stack.enter_context(module.register_forward_pre_hook(capture(key)))
            if self.aux_width:
                stack.enter_context(
                    self.block.register_forward_pre_hook(auxiliary, with_kwargs=True)
                )
            saved["logits"] = self._forward(x)
        if not {"h", "skip", "final"} <= saved.keys() or (
            self.aux_width and "aux" not in saved
        ):
            raise ValueError("Missing final decoder state")
        if not self.aux_width:
            saved["aux"] = saved["h"].new_zeros((len(x), 1))
        return saved

    def replay(self, h, skip, aux):
        """Recompute the final normalized state, retaining the gradient through h."""
        self._guard()
        if (
            h.ndim != 2
            or h.shape[1] != self.width
            or skip.shape != h.shape
            or aux.shape != (len(h), self.aux_width or 1)
        ):
            raise ValueError("Incorrect replay shapes")
        b = self.block
        t = b.mlp(h[:, None, :])
        if self.gemma:
            t = b.post_feedforward_layernorm(t)
        t = skip[:, None, :] + t
        if self.aux_width:
            gate = b.act_fn(b.per_layer_input_gate(t))
            t = t + b.post_per_layer_input_norm(
                b.per_layer_projection(gate * aux[:, None, :])
            )
        if self.gemma:
            t = t * b.layer_scalar
        return self.norm(t)[:, 0, :]

    def project(self, final):
        """Project only the two answer rows and apply the model's logit cap."""
        if final.ndim != 2 or final.shape[1] != self.width:
            raise ValueError("Expected one final state per example")
        logits = linear(final, self.weight, self.bias)
        return self.cap * (logits / self.cap).tanh() if self.cap else logits

    @torch.no_grad()
    def live(self, x, delta):
        """Write only at the final MLP input. Measure the realized displacement."""
        self._guard()
        if delta.shape != (len(x), self.width) or not delta.is_floating_point():
            raise ValueError("Expected one floating-point delta per example")
        norm = None

        def edit(module, args):
            nonlocal norm
            h = args[0]
            allowed = {x.shape[1], 1} if self.gemma else {x.shape[1]}
            if (
                norm is not None
                or h.ndim != 3
                or h.shape[1] not in allowed
                or h.shape != (len(x), h.shape[1], self.width)
            ):
                raise ValueError("Unexpected MLP input or repeated invocation")
            updated = h.clone()
            updated[:, -1] += delta
            norm = (updated[:, -1] - h[:, -1]).norm(dim=-1)
            return (updated, *args[1:])

        with self.block.mlp.register_forward_pre_hook(edit):
            logits = self._forward(x)
        if norm is None:
            raise ValueError("Missing live intervention")
        return logits, norm
