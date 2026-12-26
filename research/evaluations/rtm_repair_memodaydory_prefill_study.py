"""Separate numerical comparisons on common, unedited endpoint histories."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_prefill_trace import collect

SEEDS = tuple(range(985401, 985433))
REG = "6ecbba7d54e3bf8ac6fecb321d4c3bcbcea23b82"
ARMS = ("serial32", "parallel32", "writer32", "packed32", "serial64", "parallel64")
PAIRS = ((3, 2), (2, 1), (1, 0), (3, 0), (5, 4), (0, 4), (1, 4), (2, 4), (3, 4))


def meta():
    return {
        "registration": REG,
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "threads": 1,
        "loops": 1,
        "chunk": 2,
        "torch": str(torch.__version__),
        "params": "fp32 promoted unchanged",
        "threshold": 0.25,
        "radius": 0.05,
    }


def sweep():
    rows = [collect(seed) for seed in SEEDS]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def normalized(h):
    return h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-12)


def route42(states, relation, theta, vector):
    """All six traces of one seed, common FP64 coefficients and reductions."""
    if (
        states.shape != (6, 8, 8)
        or any(
            x.dtype != np.float64 or not np.isfinite(x).all()
            for x in (states, relation, theta, vector)
        )
        or relation.shape != (18,)
        or theta.shape != (9,)
        or vector.shape != (8,)
        or abs(np.linalg.norm(vector) - 1) > 1e-5
    ):
        raise ValueError("Unexpected synthetic endpoint inputs")
    left, right = states[:, ::2], states[:, 1::2]
    length = np.linalg.norm(states, axis=-1)
    gap = abs(left - right)
    ratio = (
        4
        * np.linalg.norm(gap, axis=-1)
        / np.maximum(length[:, ::2] + length[:, 1::2], 1e-12)
    )
    feature = np.concatenate(
        (
            normalized(left + right),
            normalized(gap),
            ratio[..., None],
            np.ones_like(ratio[..., None]),
        ),
        axis=-1,
    )
    r = feature @ relation
    g = np.where(abs(r) >= 0.25, np.clip(r, -1, 1), 4 * r * abs(r))
    pre = normalized(states) @ theta[:-1] + theta[-1]
    sign = np.where(g > 0, -1.0, 1.0)
    vote = np.sign(pre[:, ::2] + sign * pre[:, 1::2])
    a = 0.05 * np.minimum(length[:, ::2], length[:, 1::2]) * abs(g) * vote
    displacement = np.stack((a, a * sign), axis=-1).reshape(6, 8, 1) * vector
    score = normalized(states + displacement) @ theta[:-1] + theta[-1]
    strong = abs(score) >= 0.25
    peer = np.arange(8) ^ 1
    rel = r.repeat(2, axis=1)
    sent = ~strong & strong[:, peer] & (abs(rel) >= 0.25)
    bits = np.where(sent, (score[:, peer] > 0) ^ (rel > 0), score > 0)
    return {"relation": r, "score": score, "strong": strong, "sent": sent, "bits": bits}


def validate_route(h, heads, result):
    from rtm_repair_memodaydory_bridge_model import _polarity
    from rtm_repair_memodaydory_recall_model import features
    from rtm_repair_memodaydory_shadow_model import route

    w, theta, vector = map(torch.from_numpy, heads)

    def read(x):
        return (
            torch.nn.functional.normalize(x, dim=1, eps=1e-12) @ theta[:-1] + theta[-1]
        )

    for j, x in enumerate(torch.from_numpy(h)):
        r = features(x) @ w
        g = torch.where(r.abs() >= 0.25, r.clamp(-1, 1), 4 * r * r.abs())
        amount = 0.05 * x.norm(dim=1).reshape(-1, 2).amin(1) * g.abs()
        a = amount.repeat_interleave(2) * _polarity(read(x), g, g != 0)
        score = read(x + a[:, None] * vector)
        bits, strong, sent = route(score, r)
        for key, v in (
            ("relation", r),
            ("score", score),
            ("strong", strong),
            ("sent", sent),
            ("bits", bits),
        ):
            expected = v.numpy()
            actual = result[key][j]
            if expected.dtype == np.bool_:
                if not np.array_equal(actual, expected):
                    raise ArithmeticError("Endpoint routing mismatch")
            elif not np.allclose(actual, expected, atol=1e-12, rtol=1e-12):
                raise ArithmeticError("Endpoint score mismatch")


def analyze(raw):
    from rtm_repair_memodaydory_prefill_error import analyze as errors

    trace = raw["endpoints"]
    stats = errors(trace, raw["final"])
    decisions = []
    for i, h in enumerate(trace[:, :, 42]):
        heads = [raw[k][i].astype(float) for k in ("relation", "theta", "vector")]
        result = route42(h, *heads)
        validate_route(h, heads, result)
        decisions.append(result)
    data = {k: np.stack([r[k] for r in decisions]) for k in decisions[0]}
    for j, i in PAIRS:
        a, b = data["strong"], data["sent"]
        bits = data["bits"]
        early = a | b
        both = early[:, j] & early[:, i]
        stats[f"{j}vs{i}"]["read"] = {
            "maxRelationGap": float(
                abs(data["relation"][:, j] - data["relation"][:, i]).max()
            ),
            "maxScoreGap": float(abs(data["score"][:, j] - data["score"][:, i]).max()),
            "strongChanges": int((a[:, j] != a[:, i]).sum()),
            "transferChanges": int((b[:, j] != b[:, i]).sum()),
            "pendingChanges": int((early[:, j] != early[:, i]).sum()),
            "jointEarly": int(both.sum()),
            "earlyBitChanges": int((both & (bits[:, j] != bits[:, i])).sum()),
        }
    row = stats["3vs2"]
    stats["commonOptimizationPass"] = not (
        row["layer42Exceeded"]
        or row["finalExceeded"]
        or row["finalSignDisagreements"]
        or any(
            row["read"][k]
            for k in ("strongChanges", "transferChanges", "earlyBitChanges")
        )
    )
    return stats


def audit(folder, seal):
    path = folder / "prefill.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **meta(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Unrecognized protocol")
    replica = sweep()
    if set(raw) != set(replica) or any(
        v.dtype != replica[k].dtype
        or v.shape != replica[k].shape
        or not np.isfinite(v).all()
        or v.tobytes() != replica[k].tobytes()
        for k, v in raw.items()
    ):
        raise ValueError("Reproduction failed")
    return {
        "seal": seal,
        "reproduced": True,
        "registration": REG,
        "measurements": analyze(raw),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    if len(sys.argv) == 2:
        folder.mkdir()
        io.save(folder / "prefill.json", meta(), sweep())
    elif len(sys.argv) == 3:
        print(json.dumps(audit(folder, sys.argv[2]), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit("DIR [MANIFEST_SHA256]")
