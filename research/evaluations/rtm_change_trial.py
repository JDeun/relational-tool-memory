"""Blind online rollouts and common-history diagnostics. Performance is scored elsewhere."""

import base64
import json
import sys

import numpy as np
import torch
from rtm_change_direct import Direct
from rtm_change_filter import Filter
from rtm_change_memory import NEURAL, Agent, fit
from rtm_change_world import SEEDS, diagnostic, panel

BAYES = ("mixture", "independent")
UCB = ("local", "global", "window", "all")
MODES = NEURAL + BAYES + UCB


def pack(array):
    return base64.b64encode(np.asarray(array, dtype="u1").tobytes()).decode()


class DirectBatch:
    def __init__(self, size, mode, horizon):
        self.members = [Direct(mode, horizon) for _ in range(size)]

    def choose(self):
        return np.fromiter((agent.choose() for agent in self.members), dtype=np.int64)

    def record(self, actions, outcomes):
        for agent, a, y in zip(
            self.members, actions.tolist(), outcomes.tolist(), strict=True
        ):
            agent.record(a, y)

    def mean(self):
        return np.array(
            [
                [(w + 0.5) / (n + 1) for n, w in zip(k.counts, k.wins, strict=True)]
                for k in self.members
            ]
        )


def make(models, size, mode, horizon):
    if mode in UCB:
        return DirectBatch(size, mode, horizon)
    if mode in BAYES:
        return Filter(size, mode)
    return Agent(models, size, mode)


def play(models, mode, size, horizon, query):
    policy = make(models, size, mode, horizon)
    trace = np.empty((horizon, size), dtype="u1")
    for t in range(horizon):
        actions = policy.choose()
        reward = query(actions)
        policy.record(actions, reward)
        trace[t] = 2 * actions + reward
    assert query.used == horizon
    return pack(trace)


def free(models, world):
    horizon, size, _ = world.outcomes.shape
    results = {
        mode: play(models, mode, size, horizon, world.stream()) for mode in MODES
    }
    assert results["joint"] == results["external"]
    return results


def read(policy):
    ans = {"p": policy.mean().tolist(), "a": policy.choose().tolist()}
    if isinstance(policy, Agent):
        ans["state"] = policy.fingerprint()
    return ans


def forced(models, history):
    size = history.shape[1]
    answers = {}
    for mode in (*MODES, "skip_new"):
        policy = make(models, size, "joint" if mode == "skip_new" else mode, 300)
        for a, y in history[:-1].transpose(0, 2, 1):
            policy.record(a, y)
        before = read(policy)
        a, y = history[-1].T
        if mode == "skip_new":
            policy.record(a, y, final_mute=True)
        else:
            policy.record(a, y)
        answers[mode] = [before, read(policy)]
        if mode == "joint":
            # Keep the actual interactions and actions fixed. Change the last bit.
            repair = []
            for parity in (0, 1):
                ix = np.arange(parity, size, 2)
                other = np.arange(1 - parity, size, 2)
                bad = policy.correct(-1, ix, 1 - y[ix])
                restored = bad.correct(-1, ix, y[ix])
                undo = restored.correct(-1, ix, 1 - y[ix])
                redo = undo.correct(-1, ix, y[ix])
                for altered in (bad, restored, undo, redo):
                    assert torch.equal(policy.h[other], altered.h[other])
                    assert np.array_equal(policy.mean()[other], altered.mean()[other])
                entries = [read(m) for m in (bad, restored, undo, redo)]
                assert entries[0] == entries[2]
                assert entries[1] == entries[3] == answers["joint"][1]
                repair.append(entries)
    assert answers["joint"] == answers["external"]
    return {
        "common": pack(history[:, :, 0] * 2 + history[:, :, 1]),
        "responses": answers,
        "repair": repair,
    }


def execute(rep):
    seed = SEEDS[rep]
    models, train = fit(seed)
    blind = {
        "seed": seed,
        "versions": [str(np.__version__), str(torch.__version__)],
        "fit": train,
    }
    for public in (True, False):
        world = panel(seed, public)
        blind["public" if public else "unseen"] = free(models, world)
        if not public:
            blind["forced"] = forced(models, diagnostic(seed, world))
    return blind


def dump(data):
    return (
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    print(dump(execute(int(sys.argv[1]))), end="")
