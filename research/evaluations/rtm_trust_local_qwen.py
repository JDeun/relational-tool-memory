"""R1366. A differentiable write at the last token of Qwen3.5's final MLP."""

import math

import qwen35_checkpoint as checkpoint
import torch
from torch.nn import functional as F

PROMPT = "Should this past experience be used for the current tool prediction? Answer yes or no. Answer:"
LAYER = "model.language_model.layers.23"
ORDINARY = (
    "The capital of Peru is",
    "사과 두 개와 세 개를 합치면",
    "東京は日本の",
    "La capitale de la France est",
    "2 + 2 =",
    "def square(x):\n    return",
)


def basis(g):
    n = g.norm()
    assert n.isfinite() and n > 1e-9
    z = torch.randn(
        (g.numel(), 8),
        generator=torch.Generator().manual_seed(136601),
        dtype=torch.float64,
    )
    z[:, 0] = g.double().flatten()
    q, _ = torch.linalg.qr(z, mode="reduced")
    if q[:, 0] @ z[:, 0] < 0:
        q[:, 0].neg_()
    h = torch.ones(1, 1, dtype=torch.float64)
    for _ in range(3):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    a = (h @ q.T / (math.sqrt(8) * n.double())).float()
    torch.testing.assert_close(
        a @ g.flatten(), torch.full((8,), 1 / math.sqrt(8)), rtol=0, atol=1e-6
    )
    return a


class Frozen:
    def __init__(self, path):
        self.model, self.tokenizer = checkpoint.load_checkpoint(path)
        self.layer = self.model.get_submodule(LAYER)
        self.norm = self.model.model.language_model.norm
        self.mlp = self.layer.mlp
        self.ids = [
            self.tokenizer(word, add_special_tokens=False).input_ids
            for word in (" no", " yes")
        ]
        assert self.ids == [[874], [9542]]
        self.head = self.model.lm_head.weight[[874, 9542]].detach()
        cache = []

        def save(_module, inputs, out):
            cache.extend(
                [inputs[0][:, -1].detach().clone(), out[:, -1].detach().clone()]
            )

        with self.layer.post_attention_layernorm.register_forward_hook(save):
            self.baseline = self.full()
        self.residual, self.x = cache
        assert self.x.shape == self.residual.shape == (1, 1024)
        self.shifted = self.mlp.gate_proj.weight.roll(1, 0).contiguous()
        self.bases = {}
        self.gradients = {}
        for swap in (False, True):
            x = self.x.clone().requires_grad_()
            g = torch.autograd.grad(self.tail(x, swap).sum(), x)[0]
            self.bases[swap] = basis(g)
            self.gradients[str(swap)] = float(g.norm())

    def tail(self, x, swap=False):
        if swap:
            gate = F.linear(x, self.shifted)
            v = self.mlp.down_proj(self.mlp.act_fn(gate) * self.mlp.up_proj(x))
        else:
            v = self.mlp(x)
        scores = self.norm(self.residual + v) @ self.head.T
        return scores[:, 1] - scores[:, 0]

    def contrast(self, write, swap=False):
        x = self.x.expand(len(write), -1)
        with torch.no_grad():
            ref = self.tail(x, swap)
        return self.tail(x + write @ self.bases[swap], swap) - ref

    @torch.no_grad()
    def logits(self, prompt=PROMPT, n=1):
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        return self.model(
            input_ids=ids.repeat(n, 1), use_cache=False, logits_to_keep=1
        ).logits[:, -1]

    @torch.no_grad()
    def full(self, write=None):
        def inject(_module, inputs):
            x = inputs[0].clone()
            x[:, -1] += write @ self.bases[False]
            return (x,)

        if write is None:
            y = self.logits()
        else:
            with self.mlp.register_forward_pre_hook(inject):
                y = self.logits(n=len(write))
        return y[:, 9542] - y[:, 874]

    @torch.no_grad()
    def compare(self, write):
        full = self.full(write) - self.full(torch.zeros_like(write))
        replay = self.contrast(write)
        return full, replay

    def ordinary(self):
        return torch.cat([self.logits(p) for p in ORDINARY])


if __name__ == "__main__":
    import sys
    from pathlib import Path

    torch.set_num_threads(4)
    net = Frozen(Path(sys.argv[1]))
    print(net.gradients, net.baseline, net.tail(net.x))
    w = torch.randn(4, 8, generator=torch.Generator().manual_seed(136602)) * 0.1
    raw, fast = net.compare(w)
    print(raw, fast, float((raw - fast).abs().max()))
