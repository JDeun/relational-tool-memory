"""R1863. Reprice cause discrimination along each policy's own observed history."""

from unittest.mock import patch

import numpy as np
import rtm_carry_probe_allowance as choice
import rtm_carry_rollout_score as previous
import torch

trial = previous.trial
MODES = ("tool", "changeVsFault", "limited")
PATH = trial.PATH.with_name("rtm-autoresearch-1863-later.npz")
original = trial.pick


def pick(mode, j, law, profiles, channel):
    if mode == "tool":
        return original(mode, j, law, profiles, channel)
    assert mode in MODES
    replies = (channel[:, :, None, :] * law).reshape(3, 2, 3, 8, 2).sum(-2)
    ordered = replies[np.asarray(profiles) - 1]
    info, actions = choice.study.select(ordered)
    if mode == "limited":
        actions = choice.select(choice.value(ordered), info)[1]
    return int(actions.argmax())


def prepare():
    sha = trial.b.decoder.sha256_file
    assert (
        sha(trial.PATH) == previous.LOCK
        and sha(trial.source.study.PATH) == trial.source.LOCK
    )
    with (
        np.load(trial.PATH, allow_pickle=False) as old,
        np.load(trial.source.study.PATH, allow_pickle=False) as raw,
    ):
        steps = raw["steps"]
        bits = raw["bits"]
        np.testing.assert_array_equal(steps, old["steps"])
        tool = old["toolInputs"]
        actions = old["choices"][1, 4]
    data, _ = trial.trial.timing.read()
    weights = trial.b.decoder.RevisionWeights.load(trial.b.decoder.plan.WEIGHTS)
    hazard = trial.trial.timing.source.prior.hazards(np.array([data["mixtures"][4]]))[0]
    scores = np.empty((3, 384, 64, 3, 2))
    picks = np.empty((3, 384, 8), int)
    checks = []
    g = 0
    with patch.object(trial, "pick", pick):
        for i, v, entry, flags in trial.factors.history.entries(4, 16):
            assert data["sets"][i]["version"] == v
            for initial, rows, ledger in trial.factors.history.states.initial_states(
                weights, entry, i, flags, 2
            ):
                model = trial.factors.history.states.state(initial)
                np.testing.assert_array_equal(sorted(ledger), steps[g])
                args = (
                    (model.fixed + model.waiting).numpy(),
                    model.entry.sum(0)[0].numpy(),
                    rows,
                    steps[g],
                    hazard,
                )
                for c, mode in enumerate(MODES):
                    result = trial.run(args, bits[g], mode, 0.05)
                    before, law, selected = result
                    np.testing.assert_allclose(law.sum((-2, -1)), 1, atol=1e-12, rtol=0)
                    if c == 0:
                        np.testing.assert_array_equal(selected, actions[g])
                        np.testing.assert_allclose(
                            before, tool[0, g], atol=1e-12, rtol=0
                        )
                        np.testing.assert_allclose(law, tool[1, g], atol=1e-12, rtol=0)
                    if g % 32 == 0:
                        checks.append(trial.audit(args, bits[g], result, mode, 0.05))
                    scores[c, g] = law
                    picks[c, g] = selected
                g += 1
            print(v, g, flush=True)
    assert g == 384 and len(checks) == 36 and max(checks) > 0
    return {
        "source": np.array(previous.LOCK),
        "names": np.array(MODES),
        "steps": steps,
        "law": scores,
        "choices": picks,
        "withdrawal": np.array(checks),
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
    print(
        trial.b.decoder.sha256_file(PATH),
        (doc["choices"] != doc["choices"][0]).sum((1, 2)),
        (doc["withdrawal"] > 1e-12).sum(),
    )
