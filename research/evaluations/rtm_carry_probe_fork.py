"""R1865. Replace just the latest check, always starting from the tool prefix."""

import numpy as np
import rtm_carry_probe_later as policy
import torch

trial = policy.trial
LOCK = "be2402bf280fb5d21aa3bf742134ee3400c2e49c104e5713da2ca89ac0d00579"
PATH = trial.PATH.with_name("rtm-autoresearch-1865-fork.npz")
MODES = (*policy.MODES, "masked")


def fork(args, bits, j, mode):
    # No response after j may enter the fork. Discard all outputs from the
    # next check on, even though trace uses a fixed 64-step duration prior.
    calls = []

    def select(i, law, profiles, channel):
        if i > j:
            return 0
        name = mode if i == j and mode != "masked" else "tool"
        return policy.pick(name, i, law, profiles, channel)

    def read(i, slot):
        if i > j or (mode == "masked" and i == j):
            return None
        assert i == len(calls)
        calls.append(slot)
        return int(bits[i, slot])

    a, c, actions = trial.trace(*args[:4], read, args[4], "tool", 0.05, selector=select)
    assert calls == actions[: j + int(mode != "masked")]
    return a, c, np.asarray(actions[: j + 1])


def compare(args, bits, baseline, audit):
    a, c, actions = baseline
    law = np.repeat(c[None], 4, axis=0)
    picks = np.repeat(actions[None], 4, axis=0)
    changes = []
    for j, t in enumerate(args[3]):
        end = args[3][j + 1] if j < 7 else len(c)
        for k, mode in enumerate(MODES[1:], 1):
            before, result, chosen = fork(args, bits, j, mode)
            np.testing.assert_array_equal(chosen[:j], actions[:j])
            np.testing.assert_array_equal(before[: t + 1], a[: t + 1])
            np.testing.assert_array_equal(result[:t], c[:t])
            if mode == "masked":
                assert chosen[-1] == actions[j]
                changes.append(abs(result[t:end] - c[t:end]).max())
            elif chosen[-1] == actions[j]:
                np.testing.assert_array_equal(result[t:end], c[t:end])
            law[k, t:end] = result[t:end]
            picks[k, j] = chosen[-1]
            if audit:
                flips = 1 - bits
                n = j + int(mode != "masked")
                flips[np.arange(n), chosen[:n]] = bits[np.arange(n), chosen[:n]]
                u, v, w = fork(args, flips, j, mode)
                for x, y in [(u, before), (v, result), (w, chosen)]:
                    np.testing.assert_array_equal(x, y)
                if mode == "masked":
                    _, restore, old = fork(args, bits, j, "tool")
                    np.testing.assert_array_equal(old, actions[: j + 1])
                    np.testing.assert_array_equal(restore[:end], c[:end])
    return law, picks, changes


def prepare():
    sha = trial.b.decoder.sha256_file
    assert sha(policy.PATH) == LOCK
    assert sha(trial.source.study.PATH) == trial.source.LOCK
    with (
        np.load(policy.PATH, allow_pickle=False) as ref,
        np.load(trial.source.study.PATH, allow_pickle=False) as raw,
    ):
        steps, bits = raw["steps"], raw["bits"]
        np.testing.assert_array_equal(steps, ref["steps"])
        tool, actions = ref["law"][0], ref["choices"][0]
    assert steps.shape == (384, 8) and (np.diff(steps, axis=1) > 0).all()
    data, _ = trial.trial.timing.read()
    weights = trial.b.decoder.RevisionWeights.load(trial.b.decoder.plan.WEIGHTS)
    hazard = trial.trial.timing.source.prior.hazards(np.array([data["mixtures"][4]]))[0]
    laws, picks, changes = [], [], []
    for i, v, entry, flags in trial.factors.history.entries(4, 16):
        assert data["sets"][i]["version"] == v
        for initial, rows, ledger in trial.factors.history.states.initial_states(
            weights, entry, i, flags, 2
        ):
            g = len(laws)
            state = trial.factors.history.states.state(initial)
            np.testing.assert_array_equal(sorted(ledger), steps[g])
            args = (
                (state.fixed + state.waiting).numpy(),
                state.entry.sum(0)[0].numpy(),
                rows,
                steps[g],
                hazard,
            )
            base = trial.run(args, bits[g], "tool", 0.05)
            np.testing.assert_array_equal(base[1], tool[g])
            np.testing.assert_array_equal(base[2], actions[g])
            scores, selected, diffs = compare(args, bits[g], base, g % 32 == 0)
            laws.append(scores)
            picks.append(selected)
            changes.append(diffs)
        print(v, len(laws), flush=True)
    assert len(laws) == 384 and np.max(changes) > 0
    return {
        "law": np.stack(laws, axis=1),
        "choices": np.stack(picks, axis=1),
        "withdrawal": np.array(changes),
        "names": np.array(MODES),
        "steps": steps,
        "source": np.array(LOCK),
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
