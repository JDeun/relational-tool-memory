"""PORGY. Transport a scalar source score and a reference column together."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_pollock as p
import torch

s, f, o, D = p.s, p.f, p.o, p.D
GAPS = (4, 12, 24)
STORAGE = {"fp64": D, "bf16": torch.bfloat16}
QUERY_EPS = 1e-6


def schedule(base, count=8):
    rows = s.schedule(base, count)
    for row in rows:
        for source, gap in zip(s.GAPS, GAPS, strict=True):
            row[str(gap)] = row.pop(str(source))
    return rows


def sources(seeds, axis, n):
    c = (2 * torch.randint(2, (n,), generator=f.rng(seeds["source"])) - 1).to(D)
    return 2.25 * c[:, None] * axis + f.rand(f.rng(seeds["first"]), n, 8), c


def train(axis, seeds):
    x, y = sources(seeds["train"], axis, 256)
    v, t = sources(seeds["valid"], axis, 128)
    reg = torch.tensor(s.PENALTIES, dtype=D)[:, None, None]
    weights = torch.linalg.solve(
        x.T @ x + reg * torch.eye(8, dtype=D), (x.T @ y)[None, :, None]
    ).squeeze(-1)
    mse = (v @ weights.T - t[:, None]).square().mean(0)
    k = int(mse.argmin())
    return weights[k].clone(), {"penalty": s.PENALTIES[k], "mse": float(mse[k])}


def unit(x, dim):
    """Positive Euclidean scaling without model epsilon or squaring tiny inputs."""
    scale = x.abs().amax(dim=dim, keepdim=True)
    scaled = x / torch.where(scale > 0, scale, 1)
    length = scaled.norm(dim=dim, keepdim=True)
    return scaled / torch.where(length > 0, length, 1)


class Memory(NamedTuple):
    stored: torch.Tensor
    independent: torch.Tensor
    vanished: torch.Tensor
    rounded_away: torch.Tensor
    unequal: torch.Tensor
    max_error: float


def start(score, dtype):
    columns = score.new_zeros(len(score), 3, 2)
    columns[:, 0, 0] = score
    columns[:, 0, 1] = 1
    stored = columns.to(dtype)
    zero = (stored == 0).all(1)
    return Memory(
        stored,
        stored.clone(),
        torch.zeros_like(zero),
        zero & (columns != 0).any(1),
        torch.zeros_like(zero[:, 0]),
        0.0,
    )


def advance(memory, step, normalize):
    """Apply all key updates of this token, then rescale and cast for storage."""
    previous = memory.stored.double()
    key = step.key[:, :, :1]
    state = o.g.s.advance(
        previous[:, None],
        step.decay[:, :1],
        step.beta[:, :, :1],
        key,
        previous.new_zeros(*key.shape[:3], 2),
    )[:, 0]
    # This path never reads the recurrent result. It carries its own two vectors.
    direct = torch.stack(
        [p.direct_step(v, step) for v in memory.independent.double().unbind(2)], 2
    )
    vanished = memory.vanished | ((previous != 0).any(1) & (state == 0).all(1))
    if normalize:
        state = unit(state, 1)
        direct = unit(direct, 1)
    stored = state.to(memory.stored.dtype)
    direct = direct.to(memory.independent.dtype)
    if not torch.isfinite(stored).all() or not torch.isfinite(direct).all():
        raise ArithmeticError("nonfinite column")
    rounded = memory.rounded_away | ((state != 0).any(1) & (stored == 0).all(1))
    delta = (stored.double() - direct.double()).abs()
    return Memory(
        stored,
        direct,
        vanished,
        rounded,
        memory.unequal | (delta != 0).flatten(1).any(1),
        max(memory.max_error, float(delta.max())),
    )


class Read(NamedTuple):
    raw: torch.Tensor
    normalized: torch.Tensor
    projected: torch.Tensor
    rms_floor: torch.Tensor


def project(tap, query, column):
    """Change one query and one column transiently. Keep the native group RMS."""
    net, h, step, j = tap
    if j != 0:
        raise ValueError("expected first value head")
    q = step.q.clone()
    q[:, 0] = query
    state = step.cache.state.clone()
    state[:, 0, :, 0] = column * torch.sign(step.gate[:, :1])
    raw = o.b.raw(step._replace(q=q), step.cache._replace(state=state))
    gated = (raw.flatten(1) * step.gate).reshape(
        len(h), net.c["linear_num_key_heads"], -1
    )
    rms_floor = gated[:, 0].square().mean(1) <= net.c["rms_norm_eps"]
    normalized = net.norm(gated)[:, 0, 0]
    out = o.g.post(net, 4, h, step.gate, raw, Counter())
    projected = (out - h) @ f.read_vector(net, 0)
    return Read(gated[:, 0, 0], normalized, projected, rms_floor)


def evaluate(memory, tap, score, target):
    column, reference = memory.stored.double().unbind(2)
    left, right = memory.independent.double().unbind(2)
    dot = f.dot(column, reference)
    independent = f.dot(left, right)
    q = o.g.s.unit(reference)
    unscaled = unit(reference, 1)
    read = project(tap, q, column)
    exact_query = project(tap, unscaled, column)
    fixed = p.read(tap, column)
    baseline = f.sign(score)
    direct = f.sign(dot)
    native = f.sign(read.projected)
    adjusted = f.sign(exact_query.projected)
    predictions = {
        "native": native,
        "dot": direct,
        "direct": f.sign(independent),
        "first": f.sign(column[:, 0]),
        "fixed": f.sign(fixed),
        "initial": baseline,
        "unit_query": adjusted,
    }
    missing = (column == 0).all(1) | (reference == 0).all(1)
    masks = {
        **{k + "_vs_initial": v != baseline for k, v in predictions.items()},
        "column_zero": (column == 0).all(1),
        "reference_zero": (reference == 0).all(1),
        "column_vanished": memory.vanished[:, 0],
        "reference_vanished": memory.vanished[:, 1],
        "column_cast_zero": memory.rounded_away[:, 0],
        "reference_cast_zero": memory.rounded_away[:, 1],
        "dot_zero": dot == 0,
        "dot_zero_nonempty": (dot == 0) & ~missing,
        "one_or_both_zero": missing,
        "nonempty_dot_vs_initial": ~missing & (direct != baseline),
        "direct_storage_mismatch": memory.unequal,
        "direct_sign_mismatch": direct != f.sign(independent),
        "query_below_epsilon": reference.square().sum(1) <= QUERY_EPS,
        "gate_zero": tap.step.gate[:, 0] == 0,
        "raw_zero": read.raw == 0,
        "raw_vs_dot": f.sign(read.raw) != direct,
        "rms_below_epsilon": read.rms_floor,
        "rms_vs_raw": f.sign(read.normalized) != f.sign(read.raw),
        "projected_vs_rms": native != f.sign(read.normalized),
        "projected_zero": read.projected == 0,
        "projected_vs_dot": native != direct,
        "unit_query_vs_dot": adjusted != direct,
        "projection_restored_by_unit_query": (native != direct) & (adjusted == direct),
        "projection_lost_by_unit_query": (native == direct) & (adjusted != direct),
    }
    return {
        "counts": {k: int(v.sum()) for k, v in masks.items()},
        "arms": s.metrics(predictions, target),
        "max_vector_error": memory.max_error,
        "max_projection_residual": float(
            (read.normalized - read.projected).abs().max()
        ),
        "state_bytes": memory.stored[0].numel() * memory.stored.element_size(),
    }


def trial(stack, axis, gap, seeds, n=256):
    weight, meta = train(axis, seeds)
    test = seeds["test"]
    first, target = sources(test, axis, n)
    score = first @ weight
    cache = f.plain(stack, f.prefix(stack, n), first)
    paths = {
        (tag, renorm): start(score, dtype)
        for tag, dtype in STORAGE.items()
        for renorm in (False, True)
    }
    middle = f.rand(f.rng(test["middle"]), n, gap, 8)
    last = f.rand(f.rng(test["last"]), n, 8)
    words = (*middle.unbind(1), last)
    for word in words:
        cache, taps, _ = f.ticket(stack, cache, word, torch.zeros_like(word))
        tap = taps["2_0"]
        for key, old in paths.items():
            paths[key] = advance(old, tap.step, key[1])
    results = {
        tag + ("_unit" if renorm else "_raw"): evaluate(v, tap, score, target)
        for (tag, renorm), v in paths.items()
    }
    normal = f.prefix(stack, n)
    for word in (first, *words):
        normal = f.plain(stack, normal, word)
    f.check(cache, normal)
    return {
        "rows": n,
        "protected": n,
        "validation": meta,
        "zero_initial": int((score == 0).sum()),
        "rms_epsilon": float(tap.net.c["rms_norm_eps"]),
        "methods": results,
    }


def summary(rows):
    methods = {}
    for key in rows[0]["methods"]:
        per = [row["methods"][key] for row in rows]
        arms = {}
        for label in per[0]["arms"]:
            entries = [item["arms"][label] for item in per]
            diff = [a["fixed"] - a["lost"] for a in entries]
            arms[label] = {
                **{k: sum(a[k] for a in entries) for k in entries[0]},
                "gap": sum(diff),
                "loo": sum(diff) - max(diff),
            }
        methods[key] = {
            "arms": arms,
            "counts": {k: sum(a["counts"][k] for a in per) for k in per[0]["counts"]},
            "state_bytes": per[0]["state_bytes"],
            **{
                k: max(a[k] for a in per)
                for k in ("max_vector_error", "max_projection_residual")
            },
        }
    return {
        "tools": sum(r["rows"] for r in rows),
        "protected": sum(r["protected"] for r in rows),
        "zero_initial": sum(r["zero_initial"] for r in rows),
        "methods": methods,
        "environments": rows,
    }


def study(envs):
    groups = {gap: [] for gap in GAPS}
    for env in envs:
        stack = o.t.make(env["net"])
        axis = s.direction(env["direction"])
        for gap in GAPS:
            groups[gap].append(trial(stack, axis, gap, env[str(gap)]))
    return {
        "seeds": envs,
        "groups": {str(gap): summary(rows) for gap, rows in groups.items()},
        "first_sign_bits": 1,
        "query_epsilon": QUERY_EPS,
        "proof": "If Te is nonzero, (Te)^T T(ze) = z ||Te||^2. Positive rescalings of either vector after any linear step preserve this sign. Rounding need not preserve collinearity.",
        "note": "Two separately transported three-vectors at layer 2. FP64 arithmetic, cast on first write and after each later token. Unit mode rescales each nonzero column to unit Euclidean norm before each later cast. Direct carries an independent pair of vectors. Dot uses the recurrent columns. Native uses model query epsilon, actual RMS and projection. Unit_query removes query epsilon only. First and fixed use coordinate zero before and after model projection. Cast_zero and vanished distinguish storage loss from arithmetic loss. Thresholds are diagnostics only. Zero ties positive. Gaps and fixes favor native. Logical storage excludes ordinary cache and audit traces. One protected sign does not establish preservation of strength or multiple relations.",
    }


if __name__ == "__main__":
    o.t.setup()
    print(
        json.dumps(
            study(schedule(2604001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
