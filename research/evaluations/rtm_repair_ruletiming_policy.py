"""R7360. Disconnect the timing of paired edits while preserving expected counts."""

import numpy as np
import rtm_repair_rulefresh_policy as fresh
import rtm_repair_ruleonce_score as once
import rtm_repair_ruletrust_score as trust

io, PINS = fresh.io, fresh.PINS
REG = "de641fe445c59360365efcc6ccacbb2e91d410b2"
SOURCES = (7339, 7348, 7351, 7352, 7354)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-ruletiming-{label}.json"


DEST = file(7360, "policy")
POLICIES = (4, 0)


def controls(f):
    w = trust.world()
    z = trust.integrate(f)
    edit = z["edit"][:, :, POLICIES]
    mix = z["mix"].sum(2)[..., POLICIES]
    split = f["category"] == 2
    both = f["category"] == 1
    split_rate = np.einsum("ehb,shb->es", w, split)
    count = np.einsum("ehb,shb->es", w, both).sum(0)[:, None]
    rates = np.divide(
        (edit - split_rate[..., None]).sum(0),
        count,
        out=np.zeros((16, 2)),
        where=count > 0,
    ).clip(0, 1)
    chance = split[..., None] + both[..., None] * rates[:, None, None, :]
    base = np.eye(4)[None, :, None, :, None]
    repair = np.eye(4)[f["aligned"]][..., None]
    policy = base + (repair - base) * chance[:, :, :, None, :]
    shuffled = np.einsum("ehb,shbra->esra", w, policy)
    volume = np.einsum("ehb,shba->esa", w, chance)
    np.testing.assert_allclose(volume.mean(0), edit.mean(0), rtol=0, atol=1e-12)
    return {
        "rates": rates,
        "mix": mix,
        "shuffled": shuffled,
        "edit": edit,
        "volume": volume,
    }


def select(groups):
    values = groups[..., 4, 6:].mean((1, 2))
    return (values >= values.max(1, keepdims=True) - 1e-12).argmax(1) + 6


def inputs():
    d = io.load(fresh.src.DEST, PINS[7354])
    return {
        **io.load(trust.p.DEST, PINS[7348]),
        **io.load(once.p.DEST, PINS[7351]),
    }, fresh.plans(d)


def report():
    previous = io.load(once.DEST, PINS[7352])["groups"]
    results = [controls(f) for f in inputs()]
    return {
        "run": 7360,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Panel R7339 or R7354, environment, slot, final sign and policy (bounded, adaptive). Unconditional rates of editing per slot given a double disagreement. Direct indices from R7352 only.",
    }, {
        "selected": select(previous),
        **{k: np.stack([x[k] for x in results]) for k in results[0]},
    }


if __name__ == "__main__":
    io.save(DEST, *report())
