"""R5147. Exact expected loss under within-state permutations of signed reading bases."""

import json
import sys
from itertools import permutations

import numpy as np
import rtm_carry_online_budget_gate_phasefit as experiment
import torch

basis = experiment.basis
REG = "9567f2308932dd8a4b9de3abbc91be1b8bef56de"
LOCK = "d4194bb5c2bacb51a953c3bc17f71870be341941972a4adf1de3812629d083e3"
MODES = ("internal", "direct", "untied")


def pool(state, x):
    sums = x.new_zeros((12, *x.shape[1:])).index_add_(0, state, x)
    return sums, torch.bincount(state, minlength=12)


def mean_basis(sums, count):
    mu = sums / count.clamp_min(1)[:, None, None]
    mu[count == 0, :, 0] = 1
    assert abs(mu.sum(-1) - 1).max() < 1e-14
    return mu


def aggregate(group, b, c, x, second=None):
    r, k = group.T
    mean = x.mean(1)
    if second is None:
        second = x.transpose(1, 2) @ x / x.shape[1]
    gain = (b * mean[r]).sum(1) - (c * second[r]).sum((1, 2))
    return b.new_zeros(24).index_add_(0, k, gain)


def shuffled(state, prob, group, b, c):
    first, count = pool(state, prob)
    mu = first / count.clamp_min(1)[:, None, None]
    gram = prob.transpose(1, 2) @ prob / prob.shape[1]
    second = pool(state, gram)[0] / count.clamp_min(1)[:, None, None]
    fixed = aggregate(group, b, c, mu[state])
    expected = aggregate(group, b, c, mu[state], second[state])
    assert (expected <= fixed + 1e-14).all()
    return fixed, expected


def audit():
    state = torch.tensor([0, 0, 0, 2, 2])
    gen = torch.Generator().manual_seed(5147)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    prob = rand(5, 5, 6).softmax(-1)[..., 1:]
    group = torch.tensor([[0, 0], [0, 2], [1, 0], [2, 1], [3, 0], [4, 2]])
    b = rand(6, 5)
    mat = rand(6, 5, 5)
    c = mat.transpose(1, 2) @ mat
    _, expected = shuffled(state, prob, group, b, c)
    actual = []
    for ix in permutations(range(5)):
        if torch.equal(state[list(ix)], state):
            pred = prob[list(ix)]
            v = -basis.archive.fit.losses(pred[group[:, 0]], b, c)
            actual.append(prob.new_zeros(24).index_add_(0, group[:, 1], v))
    err = float(abs(torch.stack(actual).mean(0) - expected).max())
    assert len(actual) == 12 and err < 1e-12
    return err


def measure(panels, a, mode, ref):
    arrays = []
    for common, idx, read, *_ in panels:
        state, x, _, _ = basis.features(common, idx, read, a, mode)
        arrays.append((state, x, *pool(state, x)))
    results = []
    empty = []
    errors = []
    for n, (state, x, _, _) in enumerate(arrays):
        fold = ref["weights"][mode][n // 4]
        assert n in fold["held"] and fold["train"] == [
            i for i in range(12) if i // 4 != n // 4
        ]
        s, count = [sum(arrays[i][k] for i in fold["train"]) for k in (2, 3)]
        mu = mean_basis(s, count)
        empty.append(int((count[state] == 0).sum()))
        weight = torch.tensor(fold["logits"], dtype=x.dtype).softmax(-1)[..., 1:]
        _, _, _, group, b, c = panels[n]
        args = (group, b[:, 1:], c[:, 1:, 1:])
        prob = x @ weight[state]
        original = aggregate(*args, prob)
        target = original.new_tensor(ref["panels"][mode][n])
        errors.append(float(abs(original - target).max()))
        train = aggregate(*args, (mu @ weight)[state])
        local, shuffle = shuffled(state, prob, *args)
        results.append(torch.stack([original, train, local, shuffle]))
    assert max(errors) < 1e-12
    return torch.stack(results).numpy(), errors, empty


def report():
    path = basis.t.path("5146-gate-phasefit.json")
    assert basis.t.sha(path) == LOCK
    ref = json.loads(path.read_text())
    meta = basis.load()
    assert ref["source"] == experiment.LOCK and meta["series"] == [4540, 4920, 5124]
    keys = ref["keys"]
    main = np.array([k.endswith("/all") for k in keys])
    assert keys == [f"R{n}/{k}" for n in meta["series"] for k in meta["keys"]]
    panels = [basis.read(n, meta) for n in range(12)]
    result = {}
    for a, arm in enumerate(basis.ARMS):
        result[arm] = {}
        for mode in MODES:
            rows, errors, empty = measure(panels, a, mode, ref["results"][arm])
            means = rows.reshape(3, 4, 4, 24).mean(1).transpose(1, 0, 2).reshape(4, 72)
            wins = (means[:1, main] > means[1:, main] + experiment.TOL).sum(1)
            result[arm][mode] = {
                "panels": rows.tolist(),
                "error": max(errors),
                "empty": empty,
                "means": means.tolist(),
                "averages": means[:, main].mean(1).tolist(),
                "wins": wins.tolist(),
                "losses": (means[:, ~main] < -experiment.TOL).sum(1).tolist(),
                "worst": np.maximum(0, -means[:, ~main].min(1)).tolist(),
            }
        print(arm, file=sys.stderr, flush=True)
    return {
        "run": 5147,
        "registration": REG,
        "source": LOCK,
        "permutationError": audit(),
        "keys": keys,
        "order": ["original", "trainingMean", "evaluationMean", "permutation"],
        "results": result,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
