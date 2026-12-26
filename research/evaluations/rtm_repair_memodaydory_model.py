"""Short, right-padded Dory2 prefill with a single optional RTM intervention.

See docs/dory-experiment.md for the pinned NVIDIA config and test oracle.
All positions are causal. No decoding cache, no remote model code.
"""

import json
import math

import torch
import torch.nn.functional as F


def unit(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def recurrent(q, k, v, log_g, beta):
    """Scalar-time specification. Head and batch dimensions are vectorized."""
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    q = unit(q).repeat_interleave(n // h, dim=-2)
    k = unit(k).repeat_interleave(n // h, dim=-2)
    state = q.new_zeros((b, n, d, f))
    results = []
    for i in range(t):
        state = state * log_g[:, i].exp()[..., None, None]
        for j in range(m):
            key = k[:, i, j, ..., None]
            predicted = (state * key).sum(-2)
            step = beta[:, i, j, :, None] * (v[:, i, j] - predicted)
            state = state + key * step.unsqueeze(-2)
        results.append((state * q[:, i, ..., None]).sum(-2) / math.sqrt(d))
    return torch.stack(results, 1)


def parallel(q, k, v, log_g, beta):
    """Solve the strictly causal system for all delta-rule innovations.

    Each row emits beta_i * (v_i - sum_{j<i} decay_ij <k_i,k_j> innovation_j).
    A real token reads only after all its Householder updates.
    """
    b, t, h, d = q.shape
    m, n, f = v.shape[2:]
    q = unit(q).transpose(1, 2).repeat_interleave(n // h, dim=1)
    k = unit(k).reshape(b, t * m, h, d).transpose(1, 2).repeat_interleave(n // h, dim=1)
    value = v.reshape(b, t * m, n, f).transpose(1, 2)
    weight = beta.reshape(b, t * m, n).transpose(1, 2)[..., None]
    clock = log_g.transpose(1, 2).cumsum(-1).repeat_interleave(m, dim=-1)
    dist = (clock[..., None] - clock.unsqueeze(-2)).clamp_max(0).exp()
    key_t = k.transpose(-1, -2)
    lhs = torch.tril((k @ key_t) * dist * weight, diagonal=-1)
    residual = torch.linalg.solve_triangular(
        lhs, weight * value, upper=False, unitriangular=True
    )
    attend = (q @ key_t) * dist[:, :, m - 1 :: m, :]
    mask = (
        torch.arange(t * m, device=q.device) // m
        <= torch.arange(t, device=q.device)[:, None]
    )
    return ((attend.masked_fill(~mask, 0) @ residual) / math.sqrt(d)).transpose(1, 2)


class Dory:
    def __init__(self, cfg, weights, backend=parallel):
        self.c = cfg
        self.w = weights
        self.gdp = backend
        self.start = cfg["n_input_layers"]
        self.end = self.start + cfg["n_recurrent_layers"]
        if (
            cfg["model_type"] != "dory2"
            or cfg["hidden_act"] != "relu2"
            or not cfg["loop_input_mixing"]
            or cfg["n_output_layers"] + self.end != len(cfg["layer_types"])
        ):
            raise ValueError("Unsupported architecture")

    @classmethod
    def load(cls, path, backend=parallel, device="cuda"):
        from safetensors import safe_open

        cfg = json.loads((path / "config.json").read_text())
        index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        weights = {}
        for file in sorted(set(index.values())):
            with safe_open(path / file, framework="pt", device="cpu") as sf:
                for name in sf.keys():  # noqa: SIM118 - safe_open enumerates tensor names via keys()
                    if index[name] != file:
                        raise ValueError(name)
                    weights[name] = sf.get_tensor(name).to(
                        device=device, dtype=torch.float32
                    )
        if (
            weights.keys() != index.keys()
            or sum(w.numel() for w in weights.values()) != 4116202816
        ):
            raise ValueError("Expected full BF16 Dory2 4B archive")
        return cls(cfg, weights, backend)

    def linear(self, name, x):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def norm(self, x):
        return x * torch.rsqrt(
            x.square().mean(-1, keepdim=True) + self.c["rms_norm_eps"]
        )

    def mix(self, x, path, kind):
        c = self.c

        def proj(name, value=x):
            return self.linear(path + name, value)

        b, t, _ = x.shape
        if kind == "mlp":
            return proj("down_proj", F.relu(proj("up_proj")).square())
        if kind == "full_attention":
            reps = c["num_attention_heads"] // c["num_key_value_heads"]
            q, k, v = (
                proj(tag + "_proj").reshape(b, t, -1, c["head_dim"]).transpose(1, 2)
                for tag in "qkv"
            )
            out = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(reps, 1),
                v.repeat_interleave(reps, 1),
                is_causal=True,
            )
            return proj("o_proj", out.transpose(1, 2).reshape(b, t, -1))
        if kind != "linear_attention":
            raise ValueError(kind)
        m = c["linear_num_householder"]
        n, f = c["linear_num_value_heads"], c["linear_value_head_dim"]
        h, d = c["linear_num_key_heads"], c["linear_key_head_dim"]
        packed = torch.cat([proj(tag + "_proj") for tag in "vkq"], dim=-1)
        kernel = self.w[path + "conv1d.weight"][:, 0]
        width = kernel.shape[1]
        padded = F.pad(packed, (0, 0, width - 1, 0))
        convolved = (padded.unfold(1, width, 1) * kernel).sum(-1)
        v, k, q = F.silu(convolved).split((m * n * f, m * h * d, h * d), dim=-1)
        rate = self.w[path + "A_log"].exp()
        decay = -rate * F.softplus(proj("a_proj") + self.w[path + "dt_bias"])
        beta = torch.sigmoid(proj("b_proj")).reshape(b, t, m, n)
        out = self.gdp(
            q.reshape(b, t, h, d),
            k.reshape(b, t, m, h, d),
            v.reshape(b, t, m, n, f),
            decay,
            beta,
        )
        gated = out.reshape(b, t, n * f) * F.silu(proj("z_proj"))
        grouped = self.norm(gated.reshape(b, t, h, -1)).reshape(b, t, n * f)
        return proj("out_proj", grouped * self.w[path + "norm.weight"])

    def layer(self, x, j, cond=None):
        key = f"model.layers.{j}."
        u = self.norm(x) * self.w[key + "norm.weight"]
        multiplier = 1.0
        if cond is not None:

            def transform(tag, a=cond):
                return self.linear(key + "loop_conditioning." + tag, a)

            u = (1 + transform("gamma_head")) * u + transform("beta_head")
            bottleneck = transform("down_proj", u) * transform("adapter_gate")
            u = u + transform("up_proj", bottleneck)
            multiplier = 1 + transform("gate_head")
        return x + multiplier * self.mix(u, key + "mixer.", self.c["layer_types"][j])

    def conditions(self, loops):
        limit = self.c["loop_conditioning_max_loops"]
        if not 1 <= loops <= limit:
            raise ValueError("Invalid loop count")
        ref = self.w["model.embed_tokens.weight"]
        d = self.c["loop_conditioning_hidden_size"] // 2
        freq = torch.exp(
            torch.arange(d, device=ref.device, dtype=ref.dtype) * (-math.log(100.0) / d)
        )

        def embed(x):
            angle = 100.0 * x * freq
            return torch.cat((angle.cos(), angle.sin()))

        values = []
        for i in range(1, loops + 1):
            u = torch.cat((embed(i / loops), embed(loops / limit)))
            v = F.silu(self.linear("model.loop_conditioner.mlp.0", u))
            values.append(self.linear("model.loop_conditioner.mlp.2", v))
        return values

    def encode(self, ids):
        x = F.embedding(ids, self.w["model.embed_tokens.weight"])
        for j in range(self.start):
            x = self.layer(x, j)
        return x

    def finish(self, original, loops, state=None, after=None):
        if state is None:
            state = original
        conditions = self.conditions(loops)
        mix = F.softplus(self.w["model.state_update.base_alpha_raw"])
        for i, cond in enumerate(conditions):

            def seam(tag, condition=cond):
                return self.linear("model.loop_seam." + tag, condition)

            combined = state + original
            x = combined
            if i:
                norm = self.norm(x) * self.w["model.loop_seam.entry_norm.weight"]
                x = (
                    (1 + seam("entry_gamma")) * norm
                    + seam("entry_beta")
                    + seam("input_mix") * original
                )
            for j in range(self.start, self.end):
                x = self.layer(x, j, cond)
            step = torch.sigmoid(self.linear("model.state_update.proj", combined)) * mix
            proposal = state + step * (x - state)
            state = state + (seam("exit_gate") + float(i == 0)) * (proposal - state)
        if after is not None:
            state = after(state)
        for j in range(self.end, len(self.c["layer_types"])):
            state = self.layer(state, j, conditions[-1])
        return self.norm(state) * self.w["model.norm_f.weight"]

    def logits(self, ids, loops):
        return self.linear("lm_head", self.finish(self.encode(ids), loops))
