"""CHITON. Canonical precision factors under out-of-order observation removal.

Persistent state is the three upper rows of [R,b] excluding lower zeros.
Givens rotations add an observation. Hyperbolic rotations remove one.
Comparisons use freshly ordered replay as well as an independent QR solve.
"""

import json
from itertools import pairwise
from typing import NamedTuple

import torch

D = torch.float64
SIGMA = 0.75
TOL = 1e-9
POSITIONS = (1, 5, 9)
TOOLS = 128
LENGTH = 10
DIAGONAL = (0, 4, 7)
OFFSETS = (0, 4, 7, 9)


def schedule(base, n):
    names = ("truth", "input", "noise", "question")
    rows = [
        dict(zip(names, range(seed, seed + 4), strict=True))
        for seed in range(base, base + 10 * n, 10)
    ]
    ids = [s for row in rows for s in row.values()]
    if len(ids) != len(set(ids)) or not all(base <= s < base + 1000 for s in ids):
        raise ValueError("bad seeds")
    return rows


def sample(seeds, n, length):
    def draw(key, *shape):
        return torch.randn(
            n, *shape, dtype=D, generator=torch.Generator().manual_seed(seeds[key])
        )

    w = draw("truth", 3)
    x = draw("input", length, 3)
    y = (x * w[:, None]).sum(-1) + SIGMA * draw("noise", length)
    return torch.cat((x, y.unsqueeze(-1)), dim=-1), draw("question", 3)


def prior(n):
    state = torch.zeros(n, 9, dtype=D)
    state[:, DIAGONAL] = 1
    return state


def unpack(state):
    """Read the upper factor and transformed response from nine values."""
    r = state.new_zeros((len(state), 3, 3))
    r[:, 0, :] = state[:, :3]
    r[:, 1, 1:] = state[:, 4:6]
    r[:, 2, 2] = state[:, 7]
    return r, state[:, (3, 6, 8)]


def pack(r, b):
    return torch.cat(
        (r[:, 0, :], b[:, 0:1], r[:, 1, 1:], b[:, 1:2], r[:, 2, 2:], b[:, 2:3]), dim=1
    )


def change(state, record, remove=False, direct=False):
    """Apply rows in parallel. Direct uses the same nine persistent values."""
    sign = -1 if remove else 1
    work = record / SIGMA
    out = torch.empty_like(state)
    for start, end in pairwise(OFFSETS):
        old = state[:, start:end]
        pivot, z = old[:, :1], work[:, :1]
        square = pivot.square() + sign * z.square()
        if not ((pivot > 0) & (square > 0)).all():
            raise ValueError("non-positive factor pivot")
        diagonal = square.sqrt()
        u, v = old[:, 1:], work[:, 1:]
        if direct:
            # Eliminate using the updated row, without constructing a rotation.
            scale, ratio = diagonal / pivot, z / pivot
            updated = (u + sign * ratio * v) / scale
            work = scale * v - ratio * updated
        else:
            c, s = pivot / diagonal, z / diagonal
            updated = c * u + sign * s * v
            work = c * v - s * u
        out[:, start : start + 1] = diagonal
        out[:, start + 1 : end] = updated
    return out


def scan(history, direct=False):
    state = prior(len(history))
    for x in history.unbind(1):
        state = change(state, x, direct=direct)
    return state


def qr(history):
    """QR of the augmented data; choose a positive diagonal for uniqueness."""
    n = len(history)
    weighted = history / SIGMA
    x = torch.cat((torch.eye(3, dtype=D).expand(n, -1, -1), weighted[:, :, :3]), dim=1)
    y = torch.cat((history.new_zeros(n, 3), weighted[:, :, 3]), dim=1)
    q, r = torch.linalg.qr(x, mode="reduced")
    b = (q.mT @ y.unsqueeze(2)).squeeze(2)
    direction = r.diagonal(dim1=1, dim2=2).sign()
    return pack(r * direction[:, :, None], b * direction)


class Values(NamedTuple):
    state: torch.Tensor
    r: torch.Tensor
    b: torch.Tensor
    mean: torch.Tensor
    covariance: torch.Tensor
    prediction: torch.Tensor


def decode(state, question):
    r, b = unpack(state)
    identity = torch.eye(3, dtype=D).expand(len(r), -1, -1)
    rhs = torch.cat((b.unsqueeze(2), identity), dim=2)
    sol = torch.linalg.solve_triangular(r, rhs, upper=True)
    mean, inverse = sol[:, :, 0], sol[:, :, 1:]
    covariance = inverse @ inverse.mT
    if not all(torch.isfinite(x).all() for x in (state, mean, covariance)):
        raise ArithmeticError("nonfinite posterior")
    return Values(state, r, b, mean, covariance, (question * mean).sum(-1) >= 0)


def error(a, b):
    delta = (a - b).abs().flatten(1).amax(1)
    bits = (
        (a.contiguous().view(torch.int64) == b.contiguous().view(torch.int64))
        .flatten(1)
        .all(1)
    )
    return {
        "max": float(delta.max()),
        "within": int((delta <= TOL).sum()),
        "bits": int(bits.sum()),
    }


def compare(a, b):
    return {
        **{
            key: error(getattr(a, key), getattr(b, key))
            for key in ("state", "r", "b", "mean", "covariance")
        },
        "sign_difference": int((a.prediction != b.prediction).sum()),
    }


def identities(values, history):
    """Check precision and weighted observations independently of QR."""
    x, y = history[:, :, :3], history[:, :, 3:]
    precision = torch.eye(3, dtype=D) + (x.mT @ x) / SIGMA**2
    weighted = x.mT @ y / SIGMA**2
    return {
        "positive": int((values.state[:, DIAGONAL] > 0).all(1).sum()),
        "precision_residual": float((values.r.mT @ values.r - precision).abs().max()),
        "weighted_residual": float(
            (values.r.mT @ values.b.unsqueeze(2) - weighted).abs().max()
        ),
    }


def phase(history, q, edited, direct, original):
    # Fresh factorization and original-order replay never append a displaced
    # record at the end. The two incremental paths perform just one update.
    arms = {
        "update": decode(edited, q),
        "direct": decode(direct, q),
        "replay": decode(scan(history), q),
        "direct_replay": decode(scan(history, True), q),
        "qr": decode(qr(history), q),
    }
    result = {
        "checks": {name: identities(value, history) for name, value in arms.items()},
        "vs_replay": {
            name: compare(arms[name], arms["replay"])
            for name in ("update", "direct", "qr")
        },
        "vs_qr": {
            name: compare(arms[name], arms["qr"])
            for name in ("update", "direct", "replay")
        },
        "direct_vs_own_replay": compare(arms["direct"], arms["direct_replay"]),
        "update_vs_direct": compare(arms["update"], arms["direct"]),
        "sign_change_from_original": int(
            (arms["replay"].prediction != original.prediction).sum()
        ),
    }
    return result, arms


def evaluate(history, question, positions):
    before = scan(history)
    compact = scan(history, True)
    original = decode(before, question)
    original_direct = decode(compact, question)
    original_qr = decode(qr(history), question)
    out = {}
    for i in positions:
        record = history[:, i]
        kept = torch.cat((history[:, :i], history[:, i + 1 :]), dim=1)
        deleted = change(before, record, remove=True)
        direct = change(compact, record, remove=True, direct=True)
        deletion, _ = phase(kept, question, deleted, direct, original)
        reapply, arms = phase(
            history,
            question,
            change(deleted, record),
            change(direct, record, direct=True),
            original,
        )
        reapply["vs_own_original"] = {
            name: compare(arms[name], ref)
            for name, ref in (
                ("update", original),
                ("direct", original_direct),
                ("replay", original),
                ("qr", original_qr),
            )
        }
        out[str(i)] = {"delete": deletion, "reapply": reapply}
    return out


def study():
    seeds = schedule(2507001, 8)
    samples = [sample(s, TOOLS, LENGTH) for s in seeds]
    history, query = (torch.cat(parts, dim=0) for parts in zip(*samples, strict=True))
    event_bytes = history.size(-1) * history.element_size()
    return {
        "seeds": seeds,
        "tools_per_environment": TOOLS,
        "tools_per_index": len(history),
        "indices": evaluate(history, query, POSITIONS),
        "tolerance": TOL,
        "sigma": SIGMA,
        "bytes_per_tool": {
            "factor_and_b": prior(1).numel() * history.element_size(),
            "one_observation": event_bytes,
            "all_observations_for_index_only_edits": event_bytes * LENGTH,
            "retained_after_removal_without_undo": event_bytes * (LENGTH - 1),
        },
        "scope": "The same tools and questions are reused across indices. Counts are per tool and per index. Bits compare all FP64 words of each named array, including signed zero. The direct path has the same triangular state using row elimination. Observation bytes assume three inputs and one output; identifiers, queries, scratch arrays and process RSS excluded.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
