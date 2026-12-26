"""R8323. Freeze both responses for every pattern of errors in one episode."""

import numpy as np
import rtm_repair_memopair_data as p
from rtm_repair_memobindroles_policy import stack
from rtm_repair_memopair_support import infer, table

io, PINS = p.io, p.PINS
REG = "0ce71ffa03ad1ec7517bfba54e445ae77b035bac"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotimeomit-{label}.json"


DEST = file(8323, "policy")


def decide(sim, observed, states):
    z = infer(sim, observed)
    choice = z["choice"]
    tie = z["mask"].sum(1)
    rules = table()
    present = rules[:, choice].T
    peaks = z["peaks"][:, [0, 2]]
    answers = []
    for bit in (0, 1):
        admissible = present == bit
        rank = np.where(admissible[:, None], peaks, -np.inf).argmax(-1)
        keep, drop = rank.T
        after = (admissible & z["mask"]).sum(1)
        selected = np.stack(
            [
                np.where(tie == 1, keep, drop),
                keep,
                drop,
                np.where(after == 1, keep, drop),
            ],
            1,
        )
        answers.append(rules[selected[:, None], states[:, :, None]].astype(bool))
    return {"choice": choice, "tie": tie, "actions": np.stack(answers, axis=1)}


def collect(sim, archive, states):
    idx = np.arange(len(sim)), sim.argmax(1)
    rows = []
    for mask in range(256):
        damaged = np.broadcast_to(archive, (*sim.shape, 8)).astype(int)
        damaged[idx] ^= (mask >> np.arange(8)) & 1
        rows.append(decide(sim, damaged, states))
    return stack(rows)


def report():
    d = io.load(p.DEST, PINS[8272])
    rows = []
    for j, name in enumerate(p.MODELS):
        x = io.load(p.file(8273 + j, name), PINS[8273 + j])
        rows.append(collect(x["sim"], d["archiveTruth"], x["states"]))
    return {
        "run": 8323,
        "registration": REG,
        "sources": [PINS[n] for n in (8272, 8273, 8274)],
        "arms": ["pre", "keep", "drop", "post"],
        "layout": "One diagnostic per independent mask. No mask or clean data is passed to the decision function.",
    }, stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
