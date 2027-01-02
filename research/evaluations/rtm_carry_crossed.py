"""R1642. Compare the same two forward filters under different decision rules."""

import numpy as np
import rtm_carry_retained_score as previous
import torch

trial, b = previous.trial, previous.b
stream = trial.trial
PATH = trial.PATH.with_name("rtm-autoresearch-1642-crossed.npz")
RULES = ("blank", "stored", "min", "mean", "max")


def options(law, profiles, channel):
    joint = (channel[np.array(profiles) - 1] * law.sum(0)).reshape(3, 2, 8, 2).sum(2)
    p = joint.sum(-1)
    response = joint[..., 1] / p
    return p.prod(-1) * (response[:, 1] - response[:, 0]) ** 2, response


def choose(rule, empty, full):
    gains = {
        "blank": empty,
        "stored": full,
        "min": np.minimum(empty, full),
        "mean": (empty + full) / 2,
        "max": np.maximum(empty, full),
    }
    v = gains[rule]
    return int(np.argmax(v >= v.max() - 1e-12))


def run(args, bits, rule):
    steps = args[3]
    empty = []

    def record(j, slot, law, profiles):
        assert len(empty) == j
        empty.append((profiles, law))

    _, blank, _ = stream.trace(
        *args[:4], lambda j, k: None, args[4], "tool", 0.05, record=record
    )
    # Read only the matching blank prefix. It depends on no check replies.
    rows = []

    def decide(j, law, profiles, channel):
        assert j == len(rows) and empty[j][0] == profiles
        zero, probs = options(empty[j][1], profiles, channel)
        live, _ = options(law, profiles, channel)
        slot = choose(rule, zero, live)
        rows.append((slot, probs[slot], zero, live))
        return slot

    received = []

    def answer(j, k):
        assert j == len(received) and rows[j][0] == k
        received.append(bits[j, k])
        return received[-1]

    _, active, picks = stream.trace(
        *args[:4], answer, args[4], "tool", 0.05, selector=decide
    )
    assert len(received) == 8
    off = blank[..., 1].sum(-1)
    off[steps] = [row[1][bit] for row, bit in zip(rows, received, strict=True)]
    return (
        np.stack([off, active[..., 1].sum(-1)]),
        np.array(picks),
        np.array([r[2:] for r in rows]),
    )


def audit(args, bits, rule, result):
    pred, positions, gains = result
    complement = 1 - bits
    i = np.arange(8)
    complement[i, positions] = bits[i, positions]
    for a, c in zip(result, run(args, complement, rule), strict=True):
        np.testing.assert_array_equal(a, c)
    modified = bits.copy()
    modified[3:] = 1 - modified[3:]
    alt, k, v = run(args, modified, rule)
    np.testing.assert_array_equal(alt[:, : args[3][3]], pred[:, : args[3][3]])
    np.testing.assert_array_equal(k[:4], positions[:4])
    np.testing.assert_array_equal(v[:4], gains[:4])


def prepare():
    prior, _ = previous.load()
    with np.load(trial.PATH, allow_pickle=False) as f:
        slots = f["choices"][1]
    outputs = np.empty((5, 2, 384, 64))
    choices = np.empty((5, 384, 8), int)
    scores = np.empty((5, 384, 8, 2, 3))
    for g, (args, bits) in enumerate(trial.histories()):
        for i, rule in enumerate(RULES):
            result = run(args, bits, rule)
            outputs[i, :, g], choices[i, g], scores[i, g] = result
            if g % 32 == 0:
                audit(args, bits, rule, result)
    assert g == 383
    np.testing.assert_array_equal(choices[:2], slots[::-1])
    for j, k, i in ((0, 0, 2), (1, 0, 1), (1, 1, 0)):
        np.testing.assert_allclose(
            outputs[j, k], prior[1, i].reshape(384, 64), rtol=0, atol=1e-12
        )
    assert 0 <= outputs.min() <= outputs.max() <= 1
    return {
        "source": np.array(previous.LOCK),
        "modes": np.array(RULES),
        "predictions": outputs,
        "choices": choices,
        "gains": scores,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **result)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in result.items():
            np.testing.assert_array_equal(f[k], v)
    print(
        b.decoder.sha256_file(PATH),
        (result["choices"] != result["choices"][1]).sum((1, 2)),
    )
