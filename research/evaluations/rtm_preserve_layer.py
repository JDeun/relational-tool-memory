"""A trainable low-rank branch at the last MLP down projection, with cached prefixes."""

import hashlib

import numpy as np
import rtm_qwen3_stream as stream
import torch
import torch.nn.functional as F
from rtm_preserve_world import EXTS
from torch import nn

NAMES = ("Lake", "Ash", "Dune", "Reef", "Mist", "Elm", "Rain", "Flint")
GUARDS = (
    "3 + 4 = 7",
    "Five is even",
    "A square has three sides",
    "A week has seven days",
    "2는 짝수다",
    "1시간은 90분이다",
    "6은 4보다 작다",
    "5 더하기 5는 10이다",
)
HELD = (
    "8 + 7 = 15",
    "A triangle has four sides",
    "A day has twelve hours",
    "Zero is less than one",
    "Ten is greater than six",
    "Twice nine is twenty",
    "A meter has 100 centimeters",
    "3 cubed is 9",
    "3과 4의 합은 7이다",
    "십 분은 60초다",
    "정사각형의 변은 세 개다",
    "아홉은 홀수다",
    "1킬로미터는 1000미터이다",
    "12는 5의 배수다",
    "영은 일보다 작다",
    "7에 3을 더하면 11이다",
)
HELD_Y = (1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0)
CAL = np.r_[0:64, 128:136]


def prompts():
    def templates(name, suffix):
        return (
            f"Filter {name}: Can past.{suffix} pass? A yes, B no. Reply A or B.",
            f"{name} 필터에서 past.{suffix} 통과 가능? A 허용, B 거부. 한 글자로.",
            f"Is report.{suffix} allowed by filter {name}? Answer A for yes or B for no.",
            f"파일 draft.{suffix}을 {name} 필터가 받아들이나요? 허용은 A, 거부는 B로 답하세요.",
        )

    texts = [
        templates(name, ext.upper())[v]
        for v in range(4)
        for name in NAMES
        for ext in EXTS
    ]
    for text in GUARDS + HELD:
        texts.append(
            text
            + (". True? A yes, B no." if text.isascii() else ". 맞으면 A, 틀리면 B.")
        )
    assert len(set(texts)) == len(texts) == 152
    return texts


def indices(labels):
    base = np.arange(8) * 4 + np.asarray(labels)
    past = np.r_[base, base + 32, 128:136]
    query = np.r_[base + 64, base + 96, 136:152]
    return past, query


class Branch(nn.Module):
    """Factorized output update in the frozen MLP. Caching does not change the map."""

    def __init__(self, intermediate, residual, proj, norm):
        super().__init__()
        self.register_buffer("proj", proj.double()[:2])
        self.register_buffer("norm", norm.double())
        self.register_buffer("residual", residual.double())
        direction = self.norm * (self.proj[0] - self.proj[1])
        self.register_buffer("unit", F.normalize(direction, dim=0))
        initial = self.residual @ self.unit
        self.scale = max(0.001, float(initial[CAL].abs().median()))
        self.register_buffer("base", initial / self.scale)
        # Uncentred basis, fitted exclusively on old file names and guard prompts.
        h = intermediate.double()
        _, s, vt = torch.linalg.svd(h[CAL], full_matrices=False)
        self.register_buffer("basis", vt[:48].T / (s.square().sum() / len(CAL)).sqrt())
        self.register_buffer("features", h @ self.basis)
        self.coeff = nn.Parameter(
            torch.zeros(48, dtype=torch.double), requires_grad=False
        )

    def forward(self, rows, parameters=None):
        # rows: index vector, parameters: one row per hypothetical edit.
        w = self.coeff[None] if parameters is None else parameters
        delta = w @ self.features[rows, : w.shape[-1]].T
        x = (
            self.residual[rows][None, :, :]
            + (self.scale * delta[:, :, None]) * self.unit
        )
        return F.rms_norm(x, (x.shape[-1],), self.norm, 1e-6) @ self.proj.T

    @torch.no_grad()
    def install(self, weights):
        self.coeff.zero_()
        self.coeff[: len(weights)].copy_(torch.as_tensor(weights))

    @torch.no_grad()
    def decisions(self, rows, states):
        w = torch.as_tensor(np.asarray(states), dtype=torch.float64)
        logits = self.forward(rows, w)
        a = logits[:, :, 0] - logits[:, :, 1]
        g = self.base[rows] + w @ self.features[rows, : w.shape[1]].T
        assert torch.isfinite(logits).all() and torch.equal(a >= 0, g >= 0)
        return (a >= 0).numpy().astype("u1")


def load(tag):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model = stream.load(tag)
    text = prompts()
    x, layer, head, norm, lengths = stream.forward(model, text)
    with torch.no_grad():
        mlp = layer.mlp
        a = layer.post_attention_layernorm(x)
        h = mlp.act_fn(mlp.gate_proj(a)) * mlp.up_proj(a)
        residual = x + mlp.down_proj(h)
        torch.testing.assert_close(residual, stream.finish(x, layer))
        branch = Branch(h, residual, head, norm)
        # One dense reconstruction of the edited linear layer as an independent identity check.
        trial = torch.linspace(-0.4, 0.4, 48, dtype=torch.float64)
        branch.install(trial)
        delta = branch.scale * torch.outer(branch.unit, branch.basis @ trial)
        dense = residual.double() + h.double() @ delta.T
        true = (
            F.rms_norm(dense, (x.shape[1],), norm.double(), 1e-6) @ head.double()[:2].T
        )
        discrepancy = float((branch(torch.arange(len(h)))[0] - true).abs().max())
        assert discrepancy < 1.0e-8
        branch.install(torch.zeros_like(trial))
        original = branch(torch.arange(len(text)))[0]
        assert torch.equal(
            original.argmax(1), stream.output(residual, head, norm)[:, :2].argmax(1)
        )
    torch.set_num_threads(1)
    detail = {
        "tag": tag,
        "weights": stream.DIGEST[tag],
        "tokens": lengths,
        "texts": hashlib.sha256("\n".join(text).encode()).hexdigest(),
        "dense_error": discrepancy,
        "shape": [h.size(1), x.size(1)],
        "scale": branch.scale,
        "features": branch.features.tolist(),
        "base": branch.base.tolist(),
    }
    return branch, detail
