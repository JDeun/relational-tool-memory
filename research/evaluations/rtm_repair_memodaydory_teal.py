"""TEAL. Subtract the local post-gate neutral reading in a tiny Dory."""

import json

import rtm_repair_memodaydory_wagtail as w
import torch

DT = w.DT
SEEDS = range(1849101, 1849109)
TOKENS = range(16, 28)
BANDS = {
    "grid": [s * j / 32 for j in range(1, 17) for s in (-1, 1)],
    **{str(j): [-(2.0**-j), 2.0**-j] for j in (16, 32, 40)},
}
D = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=DT) / 2


def fit(embeddings, labels):
    """Two input tokens and their A signs, with no fitted answer labels."""
    return embeddings.T @ torch.linalg.solve(embeddings @ embeddings.T, labels)


def read(net, y):
    if y.shape[-1] != 4:
        raise ValueError("expected one RMS group of four values")
    return (net.norm(y) * D).sum(-1)


def expanded(y, shift, eps):
    """Reconstruct both RMS denominators from the pre-edit scalars."""
    a = (y * D).sum(-1)
    r = y.square().sum(-1)
    before = a / torch.sqrt(eps + r / 4)
    after = (a + shift) / torch.sqrt(eps + (r + 2 * shift * a + shift.square()) / 4)
    return after - before


def derivative_floor(y, eps):
    """Real-arithmetic minimum over displacements in [-1/2, 1/2]."""
    if eps <= 0:
        raise ValueError("positive RMS epsilon required")
    a = (y * D).sum(-1)
    perp = (y - a[:, None] * D).square().sum(-1)
    base = eps + perp / 4
    return base / (base + (a.abs() + 0.5).square() / 4).pow(1.5)


def scores(net, y, shift, fixed):
    # Shift is t times the token bit. The actual intervention is applied
    # after the gate, before the native RMS normalization of this group.
    neutral = read(net, y)
    edited = read(net, y + shift[..., None] * D)
    reverse = read(net, y - shift[..., None] * D)
    removed = read(net, y + torch.zeros_like(shift)[..., None] * D)
    return {
        "actual": edited - neutral,
        "direct": expanded(y, shift, net.c["rms_norm_eps"]),
        "scalar": shift,
        "fixed": edited - fixed,
        "reverse": reverse - neutral,
        "removed": removed - neutral,
    }


def audit(values, expected):
    if not all(bool(torch.isfinite(x).all()) for x in values.values()):
        raise ArithmeticError("nonfinite reading")
    actual = values["actual"]
    direct = values["direct"]
    out = {
        "n": expected.numel(),
        "max_error": float((actual - direct).abs().max()),
        "disagreement": int((actual.sign() != direct.sign()).sum()),
        "removed_nonzero": int(values["removed"].count_nonzero()),
        "removed_max": float(values["removed"].abs().max()),
        "reverse_match_original": int(((values["reverse"] * expected) > 0).sum()),
    }
    for name in ("actual", "direct", "scalar", "fixed", "reverse"):
        target = -expected if name == "reverse" else expected
        margin = values[name] * target
        out[f"{name}_margin"] = float(margin.min())
        out[f"{name}_zero"] = int((margin == 0).sum())
        out[f"{name}_fail"] = int((margin <= 0).sum())
    return out


def report(net, y, bit, labels, fixed):
    ts = torch.tensor([v for band in BANDS.values() for v in band], dtype=DT)
    values = scores(net, y, ts[:, None] * bit, fixed)
    expected = ts.sign()[:, None] * labels
    result = {}
    start = 0
    for name, band in BANDS.items():
        section = slice(start, start + len(band))
        start += len(band)
        result[name] = audit(
            {key: value[section] for key, value in values.items()}, expected[section]
        )
    return result


def origin(stack, tick):
    # WAGTAIL extracts the group gated by the current prefix. Its key is
    # zero because this intervention never changes the recurrent matrix.
    return w.extract(stack, tick, torch.zeros(3, dtype=DT))[3]


def evaluate(seed):
    stack = w.k.t.make(seed)
    net = stack.nets[-1]
    embeddings = stack.ctx.net.w["model.embed_tokens.weight"][[13, 14]]
    labels = w.k.u.SIGNS[w.k.CONFLICT, 0]
    weights = fit(embeddings, labels)
    projection = embeddings @ weights
    bit = projection.sign()
    if not bool((bit.abs() == 1).all()):
        raise ArithmeticError("token bit cannot be encoded")
    prefixes = {str(token): w.advance(stack, token) for token in TOKENS}
    ticks = {}
    for tick in (0, 1):
        fixed = read(net, origin(stack, tick))
        reports = {}
        derivative = {}
        for token, prefix in prefixes.items():
            y = origin(prefix, tick)
            derivative[token] = float(derivative_floor(y, net.c["rms_norm_eps"]).min())
            reports[token] = report(net, y, bit, labels, fixed)
        ticks[str(tick)] = {
            "prefix": reports,
            "min_derivative_by_prefix": derivative,
        }
    return {
        "fit_residual": float((projection - labels).abs().max()),
        "bit_errors": int((bit != labels).sum()),
        "ticks": ticks,
    }


def reduce_rows(rows):
    summary = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        if key.endswith("_margin"):
            summary[key] = min(values)
        elif key in ("max_error", "removed_max"):
            summary[key] = max(values)
        else:
            summary[key] = sum(values)
    return summary


def main():
    seeds = {str(s): evaluate(s) for s in SEEDS}
    ticks = [tick for obj in seeds.values() for tick in obj["ticks"].values()]
    prefixes = [r for tick in ticks for r in tick["prefix"].values()]
    return {
        "seeds": seeds,
        "summary": {b: reduce_rows([r[b] for r in prefixes]) for b in BANDS},
        "min_derivative": min(
            value for t in ticks for value in t["min_derivative_by_prefix"].values()
        ),
        "delayed_bits": 1,
        "shared_neutral_reads": 2 * len(prefixes),
        "original_neutral_reads": 2 * len(ticks),
        "scope": "One new neutral RMS group read per prefix, tick and input sign, shared over the t sweep. The fixed control uses only the original prefix. Each independent prediction needs its own neutral read if not already available. The scalar control uses only the bit and t.",
        "metrics": "Margins are signed minima. Failures include zero. Reverse is compared against the opposite target. Errors compare the actual score to the expanded direct expression. These are sign tests, not hidden-channel accuracy.",
    }


if __name__ == "__main__":
    w.k.t.setup()
    with torch.no_grad():
        print(json.dumps(main(), sort_keys=True, allow_nan=False))
