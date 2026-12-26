"""Replay the penultimate MLP and final query with two semantic value writes."""

import sys
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch


class Relay:
    """One unpadded, frozen FP32 batch. Scope eager-attention hooks serially."""

    @torch.no_grad()
    def __init__(self, net, name, tokens, mask, ids):
        if (
            name not in ("qwen", "gemma")
            or net.training
            or tokens.ndim != 2
            or tokens.dtype != torch.long
            or min(tokens.shape) < 1
            or mask.shape != (tokens.size(0), 2, tokens.size(1))
            or mask.dtype != torch.bool
            or (mask[:, 0] & mask[:, 1]).any()
            or not mask.any(-1).all()
            or len(ids) != 2
            or ids[0] == ids[1]
        ):
            raise ValueError("Expected two distinct options and disjoint token spans")
        self.net = net
        self.tokens = tokens.detach().clone()
        self.mask = mask.to(tokens.device).detach().clone()
        self.ids = list(ids)
        self.text = net.model.language_model
        self.prev, self.last = self.text.layers[-2:]
        self.attn = self.last.self_attn
        self.gemma = name == "gemma"
        if getattr(self.attn.config, "_attn_implementation", None) != "eager":
            raise ValueError("Relay requires eager attention")
        if self.gemma and (
            self.attn.layer_type != "full_attention"
            or not self.attn.is_kv_shared_layer
            or not self.prev.self_attn.is_kv_shared_layer
            or self.prev.enable_moe_block
        ):
            raise ValueError("Expected Gemma E2B with two final KV readers")
        self._module = sys.modules[type(self.attn).__module__]
        self._head = net.lm_head.weight[self.ids].detach()
        bias = getattr(net.lm_head, "bias", None)
        self._bias = None if bias is None else bias[self.ids].detach()
        self._cap = getattr(self.text.config, "final_logit_softcapping", None)
        self._ple = {}
        self._capture()

    @contextmanager
    def _intercept(self, callback):
        """Restrict the temporary Transformers dispatch hook to this final block."""
        original = self._module.eager_attention_forward
        calls = 0

        def dispatch(module, q, k, v, mask, *args, **kwargs):
            nonlocal calls
            if module is not self.attn:
                return original(module, q, k, v, mask, *args, **kwargs)
            calls += 1

            def attend(keys, values):
                return original(module, q, keys, values, mask, *args, **kwargs)

            return callback(attend, q, k, v)

        with patch.object(self._module, "eager_attention_forward", dispatch):
            yield
        if calls != 1:
            raise RuntimeError("Expected one visit to the final attention block")

    def _full(self):
        output = self.net(input_ids=self.tokens, use_cache=False, logits_to_keep=1)
        return output.logits[:, -1, self.ids]

    def _capture(self):
        def save_block(block, args, kw):
            if self.gemma and block.hidden_size_per_layer_input:
                ple = args[1] if len(args) > 1 else kw["per_layer_input"]
                self._ple[block] = ple[:, -1:].detach().clone()
            if block is self.last:
                self._rope = tuple(
                    z[:, -1:].detach().clone() for z in kw["position_embeddings"]
                )
                mask = kw.get("attention_mask")
                self._row = None if mask is None else mask[..., -1:, :].detach().clone()

        def residual(module, args):
            self._residual = args[0][:, -1].detach().clone()

        def mlp(module, args):
            self.x = args[0][:, -1].detach().clone()

        def cache(attend, q, k, v):
            self.heads, self.width = q.shape[1], q.shape[-1]
            if (
                # Gemma may keep only the final query for logits_to_keep=1 while
                # using all cached keys and values from the earlier shared block.
                (
                    q.shape[-2] != self.tokens.shape[1]
                    and not (self.gemma and q.shape[-2] == 1)
                )
                or k.shape[-2] != self.tokens.shape[1]
                or k.shape != v.shape
                or k.shape[-1] != q.shape[-1]
                or self.heads % k.shape[1]
            ):
                raise ValueError("Unexpected full attention layout")
            rms = v.float().square().sum(-1).mean(-1).sqrt()
            self.value_scale = rms.repeat_interleave(self.heads // v.size(1), dim=1)
            # Gemma shares the entire KV pair from earlier blocks. Qwen must
            # recompute its own final key and value after the relation write.
            stop = None if self.gemma else -1
            self._k = k[:, :, :stop].detach().clone()
            self._v = v[:, :, :stop].detach().clone()
            self.kv_shape = tuple(self._k.shape)
            return attend(k, v)

        norm = (
            self.prev.pre_feedforward_layernorm
            if self.gemma
            else self.prev.post_attention_layernorm
        )
        with ExitStack() as stack:
            for block in (self.prev, self.last):
                stack.enter_context(
                    block.register_forward_pre_hook(save_block, with_kwargs=True)
                )
            stack.enter_context(norm.register_forward_pre_hook(residual))
            stack.enter_context(self.prev.mlp.register_forward_pre_hook(mlp))
            stack.enter_context(self._intercept(cache))
            self.base = self._full().detach().clone()

    def _previous(self, r):
        out = self.prev.mlp(self.x + r)
        if not self.gemma:
            return self._residual + out
        layer = self.prev
        h = self._residual + layer.post_feedforward_layernorm(out)
        if layer.hidden_size_per_layer_input:
            z = layer.act_fn(layer.per_layer_input_gate(h))
            z = layer.per_layer_projection(z * self._ple[layer][:, 0])
            h = h + layer.post_per_layer_input_norm(z)
        return h * layer.layer_scalar

    def mix(self, mass):
        return mass

    @contextmanager
    def _experience(self, e, fixed, replay):
        shape = (self.x.size(0), 2, self.heads)
        if e.shape != (*shape, self.width) or (
            fixed is not None and fixed.shape != shape
        ):
            raise ValueError("Wrong experience or fixed attention dimensions")
        masses = []

        def write(attend, q, k, v):
            if replay and not self.gemma:
                k = torch.cat((self._k, k), dim=2)
                v = torch.cat((self._v, v), dim=2)
            out, weights = attend(k, v)
            # Native probabilities include all non-option tokens in the denominator.
            mass = self.mask.to(weights.dtype) @ weights[:, :, -1].transpose(1, 2)
            masses.append(mass)
            used = self.mix(mass) if fixed is None else fixed.to(mass)
            change = (used[..., None] * e.to(out)).sum(1, keepdim=True)
            last = out[:, -1:] + change
            if not replay:
                last = torch.cat((out[:, :-1], last), dim=1)
            return last, weights

        with self._intercept(write):
            yield masses

    def read(self, r, e, fixed=None):
        """Return logits, true option masses and last-block input for one query."""
        if r.shape != self.x.shape:
            raise ValueError("Wrong relation dimensions")
        h = self._previous(r.to(self.x))
        kwargs = {}
        if self.gemma:
            kwargs["per_layer_input"] = self._ple.get(self.last)
            kwargs["shared_kv_states"] = {self.attn.layer_type: (self._k, self._v)}
        with self._experience(e, fixed, replay=True) as mass:
            hidden = self.last(
                h[:, None],
                position_embeddings=self._rope,
                attention_mask=self._row,
                past_key_values=None,
                **kwargs,
            )
        logits = torch.nn.functional.linear(
            self.text.norm(hidden[:, 0]), self._head, self._bias
        )
        if self._cap is not None:
            logits = (logits / self._cap).tanh() * self._cap
        return logits, mass[0], h

    def live(self, r, e):
        """Independently run the full sequence, writing only at the final position."""
        if r.shape != self.x.shape:
            raise ValueError("Wrong relation dimensions")
        inputs = []

        def inject(module, args):
            x = args[0]
            last = x[:, -1:] + r.to(x)[:, None]
            return (torch.cat((x[:, :-1], last), dim=1), *args[1:])

        def save(module, args):
            inputs.append(args[0][:, -1].clone())

        with (
            self.prev.mlp.register_forward_pre_hook(inject),
            self.last.register_forward_pre_hook(save),
            self._experience(e, None, replay=False) as mass,
        ):
            logits = self._full()
        return logits, mass[0], inputs[0]
