"""R5782. Transfer frozen temporal estimators to an anonymous second native tool."""

import numpy as np
import rtm_regex_interventions as regex
import rtm_rounding_mixture_score as source
import torch
from rtm_carry_online_budget_confirmation_source_frontier import store_results
from torch import nn

m = source.m
data = m.data
REG = "b7ecf8c24e55c817c87ce5cbd9e6cce6d9cdaa54"
TOOL = "a1e144225539baf1b604c3fd26cef44a121bfe622a09d945ddf65a0fd046788f"
DEST = regex.DEST.with_name("rtm-autoresearch-5782-regex-reliability.json")
KEYS = ("run", "registration", "tool", "source", "arms", "seeds", "candidate")
CANDIDATE = m.ARMS.index("prefix")


def targets():
    names = ("Blue", "Steel", "North", "Acorn", "Maple", "Silver")
    samples = []
    for mask in range(1, 8):
        column = []
        for i, name in enumerate(names):
            pattern = "^" + name + r"-[0-9]{2}.end$"
            text = "header-" + str(i) + "\n" if mask & 2 else ""
            text += (name.lower() if mask & 1 else name) + f"-{21 + i}"
            text += ("\n" if mask & 4 else "#") + "end"
            column.append((pattern, text))
        samples.append(column)
    return np.array(samples)


def costs(v):
    truth = v["signatures"][None, None]
    fee = (v["queries"] >= 0).sum(-1) * 0.02
    loss = np.mean((v["forecast"] - truth) ** 2, axis=-1) + fee
    same = np.eye(len(v["signatures"]), dtype=bool)
    return np.stack([loss[:, same].mean(1), loss[:, ~same].mean(1)])


def observations(codes):
    if codes.shape != (8, 4) or len(np.unique(codes, axis=0)) != 8:
        raise ValueError("Ambiguous observed code")
    rng = np.random.default_rng(578202)
    x = data.observe(rng, m.new_schedule(rng, m.N)[:, :32], codes)
    x = x[rng.permutation(len(x))]
    ledger = x.copy()
    prior = ledger[:, -1].copy()
    idx = (prior[:, None, :4] == codes).all(-1).argmax(-1)
    ledger[:, -1, 4:8] = codes[(idx + prior[:, -1]) % 8]
    ledger[:, -1, -1] ^= 1
    bad = ledger.copy()
    ledger[:, -1] = prior
    rng = np.random.default_rng(578203)
    return (x, bad, ledger), np.stack([rng.permutation(32) for _ in x])


def frozen(v, previous, seed):
    a, b = (m.exp.reload(w) for w in v["recurrent"][seed])
    old_a, old_b = (m.exp.reload(w) for w in previous["weights"][seed])
    small = nn.Sequential(nn.Linear(32, 13), nn.Tanh(), nn.Linear(13, 1))
    nn.utils.vector_to_parameters(
        torch.from_numpy(v["mlp"][seed].copy()), small.parameters()
    )
    nets = a, b, small.eval(), old_a, old_b
    for net in nets:
        net.requires_grad_(False)
    return tuple(zip(v["component"][seed], v["mixture"][seed], strict=True)), nets


def report():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tool = data.base.pred.locked(regex.DEST, TOOL)
    assert tool["registration"] == regex.REG and tool["run"] == 5781
    v = data.base.pred.locked(m.DEST, source.HASH)
    previous = data.base.pred.locked(m.exp.DEST, m.score.SHA)
    assert tuple(v["arms"]) == m.ARMS and tuple(v["seeds"]) == m.SEEDS
    policy = costs(tool)
    variants, order = observations(tool["old"])
    x, bad, restored = variants
    assert not m.exp.unique_rows(x) & m.exp.unique_rows(v["x"])
    assert len(m.exp.unique_rows(x)) == 2048
    predictions = []
    weights = []
    for i in range(3):
        mixtures, networks = frozen(v, previous, i)
        # Verify all eighteen original estimates before transferring the weights.
        check, _ = m.evaluate(v["x"], v["permutation"], mixtures, networks)
        np.testing.assert_allclose(check, v["probabilities"][i], atol=1e-8, rtol=0)
        assert all(not p.requires_grad for net in networks for p in net.parameters())
        p = []
        w = []
        theta, mix = mixtures[1]
        for ledger in variants:
            p.append(m.evaluate(ledger, order, mixtures, networks)[0])
            w.append(
                m.responsibilities(ledger[:, :, 8].astype(float), theta[:, :32], mix)
            )
            np.testing.assert_allclose(
                p[-1][CANDIDATE], w[-1] @ theta[:, 32], atol=1e-12, rtol=0
            )
        predictions.append(p)
        weights.append(w)
    probabilities = np.array(predictions)
    posterior = np.array(weights)
    action = data.select(probabilities, policy)
    error = max(
        float(np.abs(a[:, 0] - a[:, 2]).max()) for a in (probabilities, posterior)
    )
    changed = (
        np.abs(probabilities[:, 0, CANDIDATE] - probabilities[:, 1, CANDIDATE]) > 1e-8
    ).sum(1)
    switched = (action[:, 0, CANDIDATE] != action[:, 1, CANDIDATE]).sum(1)
    return (
        {
            "run": 5782,
            "registration": REG,
            "tool": TOOL,
            "source": source.HASH,
            "arms": m.ARMS,
            "seeds": m.SEEDS,
            "candidate": CANDIDATE,
            "targetCalls": 0,
            "changed": changed.tolist(),
            "switched": switched.tolist(),
            "maxError": error,
            "verified": bool(
                error <= 1e-8
                and changed.all()
                and np.array_equal(action[:, 0], action[:, 2])
            ),
            "axes": "probabilities and choices=seed,[normal,damaged,restored],arm,history; posterior=seed,version,history,component; targets=column,variant,[pattern,text]",
        },
        {
            "probabilities": probabilities,
            "choices": action,
            "posterior": posterior,
            "x": x,
            "badX": bad,
            "restoredX": restored,
            "permutation": order,
            "costs": policy,
            "targets": targets(),
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
