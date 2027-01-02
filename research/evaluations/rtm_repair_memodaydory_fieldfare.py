"""FIELDFARE. A shared recurrent matrix B and a second path c B + U V.T.

The modified state is materialized only by the independent reference and
for auditing. For different keys, evaluate both innovations before changing
the base, then append the modified innovation and minus c times the base
innovation. For a shared key, transform U and append only the value residual.
"""

import json
import math
from typing import NamedTuple

import torch

TOL = 1e-9
DECAY = 63 / 64
BETA = 0.5
DIMS = (32, 64, 128)
SEEDS = range(3901201, 3901209)
CHECKS = (1, 4, 16)
ARMS = ("keyValueDecay", "keyValue", "value", "firstValue")


class Branch(NamedTuple):
    base: torch.Tensor
    c: float
    u: torch.Tensor
    v: torch.Tensor

    def read(self, q):
        return self.c * (q @ self.base) + (q @ self.u) @ self.v.T

    def decay(self, rate):
        return Branch(self.base * DECAY, self.c * (rate / DECAY), self.u * rate, self.v)

    def update(self, k, v, h=None, w=None):
        """None means a shared key or value."""
        value = v if w is None else w
        residual = v - k @ self.base
        if h is None:
            u = self.u - BETA * torch.outer(k, k @ self.u)
            right = self.v
            if self.c != 1 or w is not None:
                u = torch.cat((u, BETA * k[:, None]), 1)
                right = torch.cat((right, (value - self.c * v)[:, None]), 1)
        else:
            changed = value - self.read(h)
            u = torch.cat((self.u, BETA * h[:, None], -self.c * BETA * k[:, None]), 1)
            right = torch.cat((self.v, changed[:, None], residual[:, None]), 1)
        return Branch(self.base + BETA * torch.outer(k, residual), self.c, u, right)

    def storage(self):
        return self.u.numel() + self.v.numel() + int(self.c != 1)


def start(matrix):
    empty = matrix.new_empty((len(matrix), 0))
    return Branch(matrix.clone(), 1.0, empty, empty)


def full(matrix, key, value):
    return matrix + torch.outer(key, (value - key @ matrix) * BETA)


def rank(matrix):
    return int((torch.linalg.svdvals(matrix) > TOL).sum())


def fixture(seed, d):
    rng = torch.Generator().manual_seed(seed)

    def draw(*dims):
        return torch.randn(*dims, d, generator=rng, dtype=torch.float64)

    def unit(x):
        return x / x.norm(dim=-1, keepdim=True)

    return (
        draw(d),
        unit(draw(16, 3)),
        draw(16, 3),
        unit(draw(16)),
        unit(draw(4, 3)),
        draw(4, 3),
    )


def error(a, b):
    diff = (a - b).abs().max().item()
    if not math.isfinite(diff) or diff > TOL:
        raise ArithmeticError("reference disagreement")
    return diff


def trial(data, arm):
    initial, keys, values, queries, other_k, other_v = data
    d = len(initial)
    state = start(initial)
    plain, changed = initial.clone(), initial.clone()
    checks = {}
    matrix_error = read_error = 0.0
    peak = 0
    for t, query in enumerate(queries):
        rate = 7 / 8 if arm == "keyValueDecay" and t == 0 else DECAY
        state = state.decay(rate)
        plain = plain * DECAY
        changed = changed * rate
        for i in range(3):
            k, v = keys[t, i], values[t, i]
            h = (
                other_k[t, i]
                if arm in ("keyValueDecay", "keyValue") and t < 4
                else None
            )
            w = other_v[t, i] if t < (1 if arm == "firstValue" else 4) else None
            state = state.update(k, v, h, w)
            plain = full(plain, k, v)
            changed = full(changed, k if h is None else h, v if w is None else w)
        read_error = max(
            read_error,
            error(state.read(query) / math.sqrt(d), query @ changed / math.sqrt(d)),
        )
        # Audit only, excluded from persistent factor storage.
        reconstructed = state.c * state.base + state.u @ state.v.T
        matrix_error = max(
            matrix_error, error(state.base, plain), error(reconstructed, changed)
        )
        peak = max(peak, state.storage())
        if t + 1 in CHECKS:
            checks[str(t + 1)] = {
                "rank": rank(changed - plain),
                "scaledRank": rank(changed - state.c * plain),
                "terms": state.u.shape[1],
                "elements": state.storage(),
            }
    return {
        "arm": arm,
        "width": d,
        "checks": checks,
        "ratio": state.c,
        "peakElements": peak,
        "smallerAllSteps": peak < d * d,
        "matrixError": matrix_error,
        "readError": read_error,
    }


def summarize(rows):
    def span(xs):
        values = list(xs)
        return [min(values), max(values)]

    def group(d, arm):
        batch = [r for r in rows if r["width"] == d and r["arm"] == arm]
        stats = {}
        for t in map(str, CHECKS):
            table = [r["checks"][t] for r in batch]
            if len({(x["terms"], x["elements"]) for x in table}) != 1:
                raise ArithmeticError("inconsistent factor storage")
            stats[t] = {
                "rankRange": span(x["rank"] for x in table),
                "scaledRankRange": span(x["scaledRank"] for x in table),
                "terms": table[0]["terms"],
                "elements": table[0]["elements"],
            }
        return {
            "checks": stats,
            "trials": len(batch),
            "smallerAllSteps": sum(r["smallerAllSteps"] for r in batch),
            "secondMatrix": d * d,
        }

    return {
        "trials": len(rows),
        "maxMatrixError": max(r["matrixError"] for r in rows),
        "maxReadError": max(r["readError"] for r in rows),
        "byWidth": {str(d): {a: group(d, a) for a in ARMS} for d in DIMS},
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for d in DIMS:
        for seed in SEEDS:
            data = fixture(seed, d)
            for arm in ARMS:
                rows.append({"seed": seed, **trial(data, arm)})
    result = {
        "summary": summarize(rows),
        "rows": rows,
        "tolerance": TOL,
        "note": (
            "FP64 synthetic recurrence. Ranks count singular values above the absolute tolerance "
            "for W-B and W-cB. Elements count both uncompressed factors plus a nonunit ratio. "
            "Shared base, histories, temporary storage, weights and validation copies excluded. "
            "All paths reuse the same inputs per width and seed. No timing or RSS claim."
        ),
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
