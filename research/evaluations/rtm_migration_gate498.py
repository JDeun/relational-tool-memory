"""Condition Qwen3's actual SiLU gates on a learned representation of past evidence."""

import hashlib

import torch
from rtm_qwen3_stream import finish, forward, load, output
from torch import nn
from torch.nn import functional as F

NODES = ("start", "retry", "renamed")
GENERAL = (
    "Choose the larger number. A. 9 B. 2 C. 4",
    "Which one is a fruit? A. desk B. stone C. plum",
    "Which is a color? A. pencil B. red C. milk",
    "What is two plus five? A. 6 B. 7 C. 8",
    "가장 작은 수를 고르세요. A. 8 B. 4 C. 1",
    "물에 사는 동물은? A. 고래 B. 소 C. 닭",
    "과일은 무엇인가요? A. 모자 B. 포도 C. 책",
    "4에 5를 더하면? A. 9 B. 8 C. 6",
)


def prompt(node, lang, held):
    i = NODES.index(node)
    if lang == "en":
        action = (
            "A. Rename parent  B. Copy parent  C. Move children",
            "A. Rename parent  B. Copy parent",
            "A. Commit  B. Move children  C. Check one child",
        )[i]
        scene = (
            "Changing a parent key",
            "Moving children first failed",
            "Parent key changed",
        )[i]
        context = (
            "Migrate the records without breaking links. Select the next command."
            if held
            else "Choose the next step to move the key safely."
        )
    else:
        action = (
            "A. 부모 키 변경  B. 부모 복사  C. 자식 이동",
            "A. 부모 키 변경  B. 부모 복사",
            "A. 확정  B. 자식 이동  C. 자식 하나 확인",
        )[i]
        scene = ("부모 키 교체 시작", "자식을 먼저 옮기려다 실패", "부모 키 변경 성공")[
            i
        ]
        context = (
            "연결을 유지하고 데이터를 옮기려면 다음에 어떤 명령을 써야 하나요?"
            if held
            else "키를 안전하게 옮길 다음 동작을 고르세요."
        )
    return (
        context
        + "\n"
        + scene
        + "\n"
        + action
        + "\n"
        + ("Letter only." if lang == "en" else "문자 하나만 답하세요.")
    )


def index(node, lang, held):
    return 6 * int(held) + 3 * int(lang == "ko") + NODES.index(node)


def signature(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[
        :24
    ]


def derivative(g):
    s = torch.sigmoid(g)
    return s * (1 + g * (1 - s))


class Write(nn.Module):
    def __init__(self, width, units, post=False):
        super().__init__()
        self.addr = nn.Linear(width, 32, bias=False)
        self.evidence = nn.Sequential(nn.Linear(41, 64), nn.SiLU(), nn.Linear(64, 32))
        self.write = nn.Linear(32, units, bias=False)
        self.out = nn.Linear(units, 3, bias=False) if post else None

    def forward(self, x, features):
        c = self.evidence(features)
        return self.write(self.addr(x) * c), c


class Gates:
    def __init__(self, h, layer, proj, norm, units=192):
        self.h, self.layer, self.proj, self.norm = h, layer, proj[:3], norm
        mlp = layer.mlp
        xx = layer.post_attention_layernorm(h)
        self.x = xx / xx[:6].square().mean().sqrt().clamp_min(1e-8)
        self.gate = mlp.gate_proj(xx)
        self.up = mlp.up_proj(xx)
        self.base = output(finish(h, layer), self.proj, norm)
        self.rms = (finish(h, layer).square().mean(-1, keepdim=True) + 1e-6).sqrt()
        self.project = mlp.down_proj.weight.T @ (norm[:, None] * self.proj.T)
        # Select channels using only the six support prefixes, no labels or test data.
        importance = (self.up[:6].abs() / self.rms[:6]).mean(0) * self.project.std(1)
        self.idx = torch.argsort(importance, descending=True, stable=True)[:units]
        self.logit = self.project[self.idx]
        self.g = self.gate[:, self.idx]
        self.factor = self.up[:, self.idx] / self.rms

    def reduced(self, ids, delta, linear=False):
        g = self.g[ids]
        change = derivative(g) * delta if linear else F.silu(g + delta) - F.silu(g)
        return self.base[ids] + (change * self.factor[ids]) @ self.logit

    def full(self, i, delta):
        # Fold only the last two frozen linear projections into one.
        # SiLU over every neuron and multiplication by up activations execute here.
        g = self.gate[i].clone()
        g[self.idx] += delta
        value = self.layer.mlp.act_fn(g) * self.up[i]
        residual = (self.h[i] * self.norm) @ self.proj.T
        return (residual + value @ self.project) / self.rms[i]

    def unfolded(self, i, delta):
        g = self.gate[i].clone()
        g[self.idx] += delta
        h = self.h[i] + self.layer.mlp.down_proj(self.layer.mlp.act_fn(g) * self.up[i])
        return output(h, self.proj, self.norm)


def encode(tag):
    texts = [
        prompt(n, l, t) for t in (False, True) for l in ("en", "ko") for n in NODES
    ] + list(GENERAL)
    h, layer, proj, norm, lengths = forward(load(tag), texts, batch=4)
    return Gates(h, layer, proj, norm), lengths


def distill(gates, examples, post, steps=450, seed=494401001):
    torch.manual_seed(seed)
    network = Write(gates.x.size(1), len(gates.idx), post)
    optim = torch.optim.AdamW(
        network.parameters(), lr=0.005, weight_decay=0.001, foreach=False
    )
    ids = torch.tensor([NODES.index(v[0]) for v in examples])
    memory = torch.tensor([v[1] for v in examples])
    target = torch.tensor([v[2] for v in examples])
    gaps = torch.tensor([list(v[3]) + [0.0] * (3 - len(v[3])) for v in examples])
    rng = torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        idx = torch.randint(len(examples), (128,), generator=rng)
        row = ids[idx] + 3 * torch.randint(2, (128,), generator=rng)
        c = network.evidence(memory[idx])
        delta = network.write(network.addr(gates.x[:6])[row] * c)
        logits = (
            gates.base[row] + network.out(F.silu(delta))
            if post
            else gates.reduced(row, delta)
        )
        logits = logits.masked_fill(
            ((row % 3) == 1)[:, None] & (torch.arange(3) == 2), -1e6
        )
        loss = (
            F.cross_entropy(logits, target[idx])
            + 0.1 * (logits.softmax(1) * gaps[idx]).sum(1).mean()
        )
        assert torch.isfinite(loss)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optim.step()
    return network.requires_grad_(False).eval()


@torch.no_grad()
def evaluate(gates, internal, post, i, memory):
    f = torch.tensor(memory)
    delta, c = internal(gates.x[i], f)
    correction, _ = post(gates.x[i], f)
    outputs = {
        "base": gates.base[i],
        "internal": gates.full(i, delta),
        "external": gates.reduced(i, delta),
        "linear": gates.reduced(i, delta, True),
        "post": gates.base[i] + post.out(F.silu(correction)),
    }
    assert all(torch.isfinite(x).all() for x in outputs.values())
    return outputs, signature(c), delta
