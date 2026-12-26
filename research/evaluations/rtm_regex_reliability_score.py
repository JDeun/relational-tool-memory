"""R5783. Execute the locked patterns under the eight native environments."""

import re

import numpy as np
import rtm_regex_reliability as pred
from rtm_carry_online_budget_confirmation_source_frontier import store_results

m = pred.m
K = pred.CANDIDATE
DEST = pred.DEST.with_name("rtm-autoresearch-5783-regex-transfer.json")
LOCK = "74645f1674c1c618cbefdd4793c5f52bdbaddb89"
SHA = "8cacbe0c92709b3121d2473d4a41b3a667bf17036ad2561c14df4187ffe7315f"
KEYS = (
    "run",
    "registration",
    "lock",
    "predictionHash",
    "arms",
    "seeds",
    "families",
    "columns",
    "candidate",
)


def native(modes, targets):
    answers = []
    for mode in modes:
        for pattern, text in targets.reshape(-1, 2):
            matches = re.findall(
                str(pattern), str(text), flags=pred.regex.options(mode)
            )
            if len(matches) > 1:
                raise ValueError("Ambiguous match count")
            answers.append(matches[0] if matches else "")
    return np.array(answers).reshape(len(modes), *targets.shape[:2])


def group_costs(tool, truth):
    brier = ((tool["forecast"][..., None] - truth[None, None]) ** 2).mean(axis=(-1, -2))
    calls = (tool["queries"] >= 0).sum(axis=-1)
    cause = tool["posterior"].argmax(-1) != np.arange(8)[None, None, :]
    raw = np.stack([brier + float(tool["fee"]) * calls, calls, brier, cause], axis=-1)
    same = np.eye(8, dtype=bool)
    return np.stack([raw[:, mask].mean(axis=1) for mask in (same, ~same)]), raw


def report():
    v = pred.data.base.pred.locked(pred.DEST, SHA)
    tool = pred.data.base.pred.locked(pred.regex.DEST, pred.TOOL)
    assert tuple(v["arms"]) == m.ARMS and int(v["candidate"]) == K
    assert v["registration"] == pred.REG and v["tool"] == pred.TOOL
    np.testing.assert_array_equal(v["targets"], pred.targets())
    np.testing.assert_array_equal(
        v["choices"], pred.data.select(v["probabilities"], v["costs"])
    )
    outputs = native(tool["modes"], v["targets"])
    truth = (outputs != "").astype(int)
    mismatches = int((truth != tool["signatures"][:, :, None]).sum())
    costs, raw = group_costs(tool, truth)
    rng = np.random.default_rng(578202)
    path = m.new_schedule(rng, m.N)
    x = pred.data.observe(rng, path[:, :32], tool["old"])
    order = rng.permutation(len(x))
    np.testing.assert_array_equal(v["x"], x[order])
    p = v["probabilities"]
    choices = v["choices"]
    delta = np.max(np.abs(v["posterior"][:, 0] - v["posterior"][:, 2]), axis=(1, 2))
    restored = (delta <= 1e-8) & (np.abs(p[:, 0] - p[:, 2]).max(axis=(1, 2)) <= 1e-8)
    restored &= (choices[:, 0] == choices[:, 2]).all(axis=(1, 2))
    changed = (np.abs(p[:, 0, K] - p[:, 1, K]) > 1e-8).any(-1)
    active = (tool["queries"] >= 0).any(-1)
    intervention = bool(
        active.any()
        and np.array_equal(active, (tool["forecast"] != tool["corrupted"]).any(-1))
        and np.max(np.abs(tool["corrected"] - tool["forecast"])) <= 1e-8
        and np.max(np.abs(tool["restoredPosterior"] - tool["posterior"])) <= 1e-8
    )
    obs, ideal = m.score.metrics(
        costs, path[order, 32], p[:, 0], choices[:, 0], choices[:, 1]
    )
    obs = pred.source.restore_order(obs, order)
    family = m.score.by_type(obs, m.N).mean(-2)
    means = obs.mean(axis=-2)
    diff = m.score.by_type(obs[..., 0:1] - obs[:, K : K + 1, :, 0:1], m.N)[..., 0]
    gain = diff.mean(axis=(2, 3))
    se = np.sqrt(diff.var(axis=-1, ddof=1).sum(-1) / m.N) / 4
    switches = (choices[:, 0] != choices[:, 0, K : K + 1]).sum(-1)
    compare = (np.delete(gain, K, axis=1) >= 0.001).all(axis=1)
    passed = compare & restored & changed & intervention & (switches > 0).any(1)
    return (
        {
            "run": 5783,
            "registration": pred.regex.REG,
            "lock": LOCK,
            "predictionHash": SHA,
            "arms": m.ARMS,
            "columns": m.score.COLS,
            "seeds": m.SEEDS,
            "families": pred.data.FAMILIES,
            "candidate": K,
            "targetCalls": int(outputs.size),
            "mismatches": mismatches,
            "intervention": intervention,
            "means": means.tolist(),
            "ideal": float(ideal.mean()),
            "gain": gain.tolist(),
            "pairedSE": se.tolist(),
            "passed": passed.tolist(),
            "restored": restored.tolist(),
            "predicted": (gain[:, [0, m.ARMS.index("hmm")]] > 0).tolist(),
            "axes": "obs=seed,arm,unshuffled history,column; gain=control minus prefix loss; order maps shuffled to original; outputs=current,column,variant; perPair=policy,old,current,[loss,probes,brier,cause error]",
        },
        {
            "path": path,
            "order": order,
            "obs": obs,
            "means": means,
            "byFamily": family,
            "gain": gain,
            "pairedSE": se,
            "outputs": outputs,
            "truth": truth,
            "perPair": raw,
            "ideal": ideal[np.argsort(order)],
            "costs": costs,
            "passed": passed,
            "restored": restored,
            "switches": switches,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
