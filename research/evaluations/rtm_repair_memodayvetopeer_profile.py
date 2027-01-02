"""Post hoc algebraic checks of conflicting reports and reuse sensitivity."""

import numpy as np
import rtm_repair_memodayaxis_data as axis
import rtm_repair_memodaypriority_data as priority
import rtm_repair_memodayservice_data as serving
from rtm_repair_memodaymigration_policy import BITS
from rtm_repair_memodayvetopeer_policy import controls


def audit_previous():
    from rtm_repair_memodayalignment_data import labels

    sources = labels(serving.read(8980)["seeds"])["source"][1].reshape(16, 8)
    for n, chosen in zip((8982, 8983), serving.read(8984)["choice"], strict=True):
        raw = serving.read(n)
        changed = chosen[1] != chosen[2]
        votes = (raw["history"][1, ..., 1] == raw["history"][1, ..., 2]).astype(int)
        queried = (raw["actions"][1, ..., None] == np.arange(8)).any(-2)
        np.testing.assert_array_equal(votes[changed], np.tile([1, 0], (8, 1)))
        if queried[changed].any():
            raise ValueError("Fresh diagnosis exists")
        np.testing.assert_allclose(raw["prob"][2][changed], 0.5, atol=1e-12, rtol=0)
        print(
            n,
            "BA unqueried disagreements",
            changed.sum(),
            "true B",
            sources[changed].sum(),
        )


def enumerate_votes(params):
    # The addresses are exchangeable. Rename the three distinct probes 0,1,2.
    h = np.repeat(BITS * 2 - 1, 8, axis=0)[None]
    y = np.tile(BITS[:8, :3], (1, 256, 1))
    rows = np.stack([np.zeros_like(y), np.ones_like(y), y], axis=-1)
    actions = np.broadcast_to(np.arange(3), y.shape)
    p = controls(h, actions, rows, 0.7)[0, 0]
    v = np.zeros_like(h)
    v[..., :3] = 2 * y - 1
    peers = h * ((h * v).sum(-1, keepdims=True) - h * v)
    a, b = params
    original = a * v + b * peers
    protect = np.where(v != 0, a * v, original)
    half = a * v + 0.5 * b * peers
    for z in (protect, half):
        np.testing.assert_array_equal(z[0] > 0, p > 0.5 + 1e-12)
    return len(p), int(((original > 0) != (protect > 0)).sum()), np.min(np.abs(p - 0.5))


def reuse():
    s = axis.read(8996)
    for m in range(2):
        raw = axis.read(8993 + m)
        serving_ms = raw["wallMs"].sum((1, 2, 3))
        setup = raw["setupMs"].sum()
        print(axis.MODELS[m], "references", int(raw["gate"].sum()), "setup ms", setup)
        for k in (1, 5):
            # Best-case repetition with the same accuracy, times and reference bank.
            hits = s["hits"][m, k]
            saved = 1000 * hits / s["goodput"][m, 0] - serving_ms[k]
            repeats = int(np.floor(setup / saved)) + 1 if saved > 0 else None
            print(
                axis.ARMS[k],
                "no setup correct/s",
                1000 * hits / serving_ms[k],
                "blocks to beat plain",
                repeats,
            )


if __name__ == "__main__":
    audit_previous()
    print(
        "patterns, changed decisions, smallest mixed margin",
        enumerate_votes(priority.read(8999)["params"]),
    )
    reuse()
