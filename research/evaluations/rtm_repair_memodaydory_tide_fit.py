"""Trust and intervention risk share the sparse 6 -> 8 state change."""

import torch
from rtm_repair_memodaydory_tide_native import effect
from torch import nn
from torch.nn import functional as F

SEEDS = (992101, 992102)
WIDTH = 22
DT = torch.float64


def paired(pair, u):
    if len(pair) != 2 or any(
        r[:2] != [u, i] or type(r[2]) is not int or r[2] not in (0, 1)
        for i, r in enumerate(pair)
    ):
        raise ValueError("Invalid intervention")
    return pair[0][2] ^ pair[1][2]


def basis(row):
    n, x = row["n"], row["x"]
    if (
        len(row["old"]) != 1 + n
        or row["anchor"][:2] != [x, 0]
        or not 0 < x < (1 << n) - 1
    ):
        raise ValueError("Incomplete evidence")
    p = paired(row["old"][0], 0)
    h = sum((p ^ paired(v, 1 << i)) << i for i, v in enumerate(row["old"][1:]))
    if h.bit_count() not in (1, 2):
        raise ValueError("Incompatible old rule")
    return h, p


def law(h, p, u):
    return p ^ ((h & u).bit_count() & 1)


def prior_bit(row):
    h, p = basis(row)
    return row["anchor"][2] ^ law(h, p, row["x"])


def encode(row, option=None, pair=None):
    """Only inputs, recorded effects and reconstructed previous rule."""
    n, x = row["n"], row["x"]
    mask, p = basis(row)
    initial = row["initial"]
    r = initial[0][0]
    if r in (0, x):
        raise ValueError("Invalid first intervention")
    observed = paired(initial, r)
    pending = option is not None
    if pending and (option not in row["options"] or option in (x, r)):
        raise ValueError("Invalid next intervention")
    if pair is not None and not pending:
        raise ValueError("Hidden probe")
    u = option if pending else 0
    after = pair is not None
    m = mask.bit_count()

    def sign(value):
        return 2 * int(value) - 1

    def share(v):
        return v.bit_count() / n

    def describe(v):
        return [share(v), (mask & v).bit_count() / m, sign(law(mask, p, v))]

    # Retain counts as proportions and n, including the old-cause overlap.
    values = [
        n / 8,
        m / 2,
        sign(p),
        *describe(x),
        *describe(r),
        share(x ^ r),
        sign(observed),
        sign(observed == law(mask, p, r)),
        int(pending),
        int(after),
        *(describe(u) if pending else [0] * 3),
        share(x ^ u) if pending else 0,
        share(r ^ u) if pending else 0,
        sign(paired(pair, u)) if after else 0,
        sign(paired(pair, u) == law(mask, p, u)) if after else 0,
        (x & r & mask).bit_count() / m,
    ]
    if len(values) != WIDTH:
        raise ValueError("Unexpected feature width")
    return values


def prompt_index(n):
    if n % 12:
        raise ValueError("Expected twelve histories per prompt pair")
    return torch.arange(n // 6).reshape(-1, 1, 2).expand(-1, 12, -1).reshape(-1)


def base_features(rows, branches=None):
    # [before, three pending, three separate completed branches] x worlds x languages
    views = [[encode(r) for r in rows]]
    views.extend([[encode(r, r["options"][j]) for r in rows] for j in range(3)])
    if branches is not None:
        views.extend(
            [
                [
                    encode(r, r["options"][j], p[j])
                    for r, p in zip(rows, branches, strict=True)
                ]
                for j in range(3)
            ]
        )
    return torch.tensor(views, dtype=DT).repeat_interleave(2, dim=1)


class Controller(nn.Module):
    def __init__(self, direct):
        super().__init__()
        self.write = nn.Sequential(
            nn.Linear(WIDTH, 48, dtype=DT),
            nn.Tanh(),
            nn.Linear(48, 64, dtype=DT),
            nn.Tanh(),
        )
        self.read = nn.Linear(32, 2, dtype=DT)
        self.bypass = nn.Linear(64, 32, dtype=DT) if direct else None

    def forward(self, v, data, index, *, folded=True, direction=1):
        if v.shape[-2:] != (len(index), WIDTH) or direction not in (-1, 0, 1):
            raise ValueError("Bad input view or write direction")
        change = 4 * direction * self.write(v.reshape(-1, WIDTH))
        if self.bypass is not None:
            z = self.bypass(change)
        else:
            ids = index.repeat(len(change) // len(index))
            z = effect(data, ids, change, folded=folded)
        return self.read(z.tanh()).reshape(*v.shape[:-1], 2)


def loss(logits, labels):
    pre = F.binary_cross_entropy_with_logits(logits[0, :, 0], labels)
    current = logits[4:, :, 0]
    post = F.binary_cross_entropy_with_logits(current, labels.expand_as(current))
    # No gradient from the choice error into the teacher outcome.
    actual = (current.detach().sigmoid() - labels).square()
    risk = F.mse_loss(logits[1:4, :, 1].sigmoid(), actual)
    return post + 0.5 * pre + 4 * risk


def train(data, rows, branches, targets, seed, *, direct, steps=96):
    if seed not in SEEDS or not all(type(v) is int and v in (0, 1) for v in targets):
        raise ValueError("Invalid seed or label")
    labels = torch.tensor(
        [prior_bit(r) == y for r, y in zip(rows, targets, strict=True)], dtype=DT
    ).repeat_interleave(2)
    inputs = base_features(rows, branches)
    index = prompt_index(len(rows))
    torch.manual_seed(seed)
    net = Controller(direct)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.007, weight_decay=0.01, foreach=False
    )
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        obj = loss(net(inputs, data, index), labels)
        obj.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return net.eval()


def next_features(rows, chosen, lookup, *, revision="live"):
    """Only the selected pair is looked up. A half pair cannot give an effect."""
    if revision not in ("live", "edited", "withdrawn", "restored"):
        raise ValueError("Bad revision")
    out = []
    if len(chosen) != 2 * len(rows):
        raise ValueError("Wrong number of actions")
    for i, k in enumerate(chosen):
        row = rows[i // 2]
        u = row["options"][int(k)]
        original = lookup(i // 2, k)
        paired(original, u)
        ledger = {s: y for _, s, y in original}
        if revision != "live":
            ledger[1] ^= 1
        if revision in ("withdrawn", "restored"):
            del ledger[1]
        if revision == "restored":
            ledger[1] = original[1][2]
        pair = [[u, s, y] for s, y in ledger.items()]
        out.append(encode(row, u, pair) if len(pair) == 2 else encode(row))
    return torch.tensor(out, dtype=DT)
