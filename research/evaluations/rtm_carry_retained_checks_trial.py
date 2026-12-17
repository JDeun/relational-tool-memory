"""R1640. Cross retained and current evidence at fixed and recomputed probe locations."""

import numpy as np
import rtm_carry_rollout_score as source
import torch

trial, b = source.trial, source.b
factors = trial.factors
PATH = trial.PATH.with_name("rtm-autoresearch-1640-retained.npz")
POLICIES = ("same", "tool")
MODES = ("retained", "fixed", "fresh", "past", "none")


def prior_stream(args, bits, mode, retain):
    captures = []

    def record(index, slot, law, order):
        assert len(captures) == index
        channel = np.where(trial.trial.REPLY > 0.5, 0.95, 0.05)
        joint = (channel[np.array(order) - 1] * law.sum(0)).reshape(3, 2, 8, 2).sum(2)
        pre = float(law[:, 1::2].sum())
        np.testing.assert_allclose(joint.sum(1)[:, 1], pre, rtol=0, atol=1e-12)
        captures.append((slot, pre, joint[..., 1] / joint.sum(-1)))

    def read(j, k):
        assert len(captures) == j + 1 and k == captures[j][0]
        return int(bits[j, k]) if retain else None

    _, law, chosen = trial.trace(*args[:4], read, args[4], mode, 0.05, record=record)
    slots, prior, options = map(np.array, zip(*captures, strict=True))
    np.testing.assert_array_equal(slots, chosen)
    return law[..., 1].sum(-1), slots, prior, options


def apply_answers(initial, steps, choices, options, bits):
    out = initial.copy()
    j = np.arange(len(steps))
    out[steps] = options[j, choices, bits[j, choices]]
    return out


def ablate(args, bits, mode):
    steps = args[3]
    full, k, pre, seen = prior_stream(args, bits, mode, True)
    blank, j, no_prior, empty = prior_stream(args, bits, mode, False)
    np.testing.assert_allclose(no_prior, blank[steps], rtol=0, atol=1e-12)
    past = full.copy()
    past[steps] = pre
    np.testing.assert_allclose(
        apply_answers(past, steps, k, seen, bits), full, rtol=0, atol=1e-12
    )
    fixed = apply_answers(blank, steps, k, empty, bits)
    fresh = apply_answers(blank, steps, j, empty, bits)
    assert k[0] == j[0]
    out = np.stack([full, fixed, fresh, past, blank])
    np.testing.assert_allclose(
        out[:3, : steps[0] + 1],
        np.broadcast_to(full[: steps[0] + 1], out[:3, : steps[0] + 1].shape),
        rtol=0,
        atol=1e-12,
    )
    if mode == "same":
        np.testing.assert_array_equal(fixed, fresh)
    return out, np.stack([k, j])


def histories():
    source.load()
    assert b.decoder.sha256_file(trial.source.study.PATH) == trial.source.LOCK
    with np.load(trial.source.study.PATH, allow_pickle=False) as f:
        bits, steps = f["bits"], f["steps"]
    data, _ = trial.trial.timing.read()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    hazard = trial.trial.timing.source.prior.hazards(np.array([data["mixtures"][4]]))[0]
    g = 0
    for i, v, entry, flags in factors.history.entries(4, 16):
        assert data["sets"][i]["version"] == v
        for initial, rows, ledger in factors.history.states.initial_states(
            weights, entry, i, flags, 2
        ):
            model = factors.history.states.state(initial)
            np.testing.assert_array_equal(sorted(ledger), steps[g])
            args = (
                (model.fixed + model.waiting).numpy(),
                model.entry.sum(0)[0].numpy(),
                rows,
                steps[g],
                hazard,
            )
            yield args, bits[g]
            g += 1
        print(v, g, flush=True)
    assert g == 384


def prepare():
    results = []
    for g, (args, bits) in enumerate(histories()):
        rows = []
        for mode in POLICIES:
            pred, choices = ablate(args, bits, mode)
            if g % 32 == 0:
                modified = bits.copy()
                modified[4:] = 1 - modified[4:]
                alt, k = ablate(args, modified, mode)
                stop = args[3][4]
                np.testing.assert_array_equal(pred[:, :stop], alt[:, :stop])
                np.testing.assert_array_equal(choices[:, :5], k[:, :5])
            rows.append((pred, choices))
        results.append(rows)
    preds = np.array([[z[0] for z in r] for r in results]).transpose(1, 2, 0, 3)
    choices = np.array([[z[1] for z in r] for r in results]).transpose(1, 2, 0, 3)
    np.testing.assert_array_equal(preds[0, -1], preds[1, -1])
    with np.load(trial.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(choices[:, 0], f["choices"][1, [0, 4]])
        np.testing.assert_allclose(
            preds[:, 0], f["predictions"][1, [0, 4]], rtol=0, atol=1e-12
        )
        steps = f["steps"]
    assert 0 <= preds.min() <= preds.max() <= 1
    return {
        "source": np.array(source.LOCK),
        "policies": np.array(POLICIES),
        "modes": np.array(MODES),
        "predictions": preds,
        "choices": choices,
        "steps": steps,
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
        (result["choices"][:, 0] != result["choices"][:, 1]).sum((1, 2)),
    )
