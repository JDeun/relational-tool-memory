"""R7438. Freeze paired choices before comparing anonymous execution memories."""

import numpy as np
import rtm_repair_apimemo_check as check
import rtm_repair_apimemo_data as src
from rtm_repair_apimemo_relation import compare

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7438, "policy")


def inputs():
    d = io.load(src.DEST, PINS[7435])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7436)]
    for capture in raw:
        check.history_tokens(capture)
    return d, raw


def paired(logits):
    """Recover the first option's contrast across the two displays."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (25, 128, 2) or not np.isfinite(logits).all():
        raise ValueError("Invalid anonymous display logits")
    evidence = (logits[..., 0] - logits[..., 1]).reshape(25, 32, 2, 2)
    gap = evidence[..., 0] - evidence[..., 1]
    worlds = np.concatenate((gap[:1], gap), axis=0).reshape(13, 2, 32, 2)
    return worlds.transpose(2, 3, 1, 0)


def direct(runs):
    """Supply only recorded arguments and values, with query outputs as options."""
    if runs.shape != (32, 3, 3):
        raise ValueError("Expected 32 pairs with two records and one query")
    result = np.empty((32, 2, 4), dtype=np.float64)
    for item, (past, probe, query) in enumerate(runs):
        for world in range(2):
            current = (probe[0], probe[1 + world], *query)
            result[item, world, :3] = compare(past[0], past[1 + world], *current)
            result[item, world, 3] = compare(past[0], past[2 - world], *current)[2]
    return result


def freeze(d, raw):
    if len(raw) != 2 or not np.array_equal(d["rows"], list(np.ndindex(32, 2, 2))):
        raise ValueError("Unexpected backbone count or display order")
    checks = np.stack([check.physical(r) for r in raw])
    margin = np.empty((2, 32, 2, 2, 17), dtype=np.float64)
    margin[..., :13] = np.stack([paired(r["logits"]) for r in raw])
    margin[..., 13:] = direct(d["runs"])[:, None]
    votes = np.where(abs(margin) <= 1e-12, 0, np.sign(margin)).astype(np.int8)
    return {
        "votes": votes,
        "margin": margin,
        "checks": checks,
        "passed": (checks <= 1e-5).all(1),
        "threshold": np.array([0.05, 0.01, 0.01, 0.01, 0.01]),
        "control": np.array([0, 1, 2, 3, 15]),
    }


def report():
    return {
        "run": 7438,
        "registration": REG,
        "sources": [PINS[n] for n in (7435, 7436, 7437)],
        "layout": "Model, pair, language, world, method. Shared neutral, twelve design pairs, then relation gaps from past, probe, mean and conflicting mean. Positive selects the first canonical output. Physical checks cover repair and unrelated prompts.",
    }, freeze(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
