"""R1887. Rebuild paired training observations along the aligned inspection path."""

from functools import partial

import numpy as np
import rtm_carry_probe_aligned_receipts as acquire
import torch

data = acquire.data
trial = data.trial
PATH = data.PATH.with_name("rtm-autoresearch-1887-aligned-data.npz")
LOCK = "39f6f66cecad04ec29e5965ba34b311d4fd6ea28ed320ebbccd5cb338fed0402"
PRIOR = "bd5830fac9d058d2171f6ab5e8f605465f125b4bbe55341ef92a843ddaca1968"


def replay(args, ledger, error, *, slots):
    steps = args[3]
    evidence = []

    def read(j, slot):
        assert slot == slots[j]
        return ledger.get(steps[j])

    def select(j, *unused):
        return slots[j]

    a, x, picks = trial.trace(
        *args[:4], read, args[4], "tool", error, selector=select, evidence=evidence
    )
    assert picks == slots and np.min(evidence) > 0
    return a, x, np.log(evidence)


def prepare():
    sha = trial.b.decoder.sha256_file
    assert sha(acquire.PATH) == LOCK and sha(data.PATH) == PRIOR
    doc = trial.b.fresh.read(acquire.PATH)
    assert doc["source"] == data.timing.TRAIN and len(doc["rows"]) == 128
    records, steps, indices = [], [], []
    for r, h in zip(doc["rows"], acquire.histories(), strict=True):
        v, j, run, _, args, original = h
        assert (v, j, run) == (r["version"], r["index"], r["fixture"])
        checks = r["checks"]
        assert [c["step"] for c in checks] == args[3]
        slots = [c["branch"] for c in checks]
        ledger = {c["step"]: c["bit"] for c in checks}
        assert all(
            ledger[t] == original[t]
            for t, k in zip(args[3], slots, strict=True)
            if k == 0
        )
        replay_fixed = partial(replay, slots=slots)
        pair = data.pairs(args, ledger, replay=replay_fixed)

        def read(i, slot, slots=slots, checks=checks):
            assert slot == slots[i]
            return checks[i]["bit"]

        _, ref, picked = trial.trace(*args[:4], read, args[4], "tool", 0.05)
        assert slots == picked
        np.testing.assert_array_equal(ref, pair[0][0])
        idx = j % 8
        t = args[3][idx]
        flipped = ledger | {t: 1 - ledger[t]}
        _, back, _ = replay_fixed(args, flipped | {t: ledger[t]}, 0.05)
        np.testing.assert_array_equal(back, ref)
        records.append(pair)
        steps.append(args[3])
        indices.append(slots)
        if j == 31:
            print(v, len(records), flush=True)
    raw, m, u = map(np.stack, zip(*records, strict=True))
    _, lag = data.source.earlier.score.study.source.study.windows(np.asarray(steps))
    with np.load(data.PATH, allow_pickle=False) as old:
        np.testing.assert_array_equal(old["lag"], lag)
        oldraw = old["raw"][0]
        np.testing.assert_array_equal(oldraw[lag < 0], raw[:, 0][lag < 0])
    return {
        "source": np.array(LOCK),
        "prior": np.array(PRIOR),
        "raw": raw.swapaxes(0, 1),
        "m": m,
        "u": u.swapaxes(0, 1),
        "lag": lag,
        "slots": np.array(indices),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(trial.b.decoder.sha256_file(PATH), (doc["lag"] > 0).sum())
