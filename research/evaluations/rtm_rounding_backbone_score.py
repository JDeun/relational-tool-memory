"""R5777. Score two independently locked backbone archives on the same new histories."""

import numpy as np
import rtm_rounding_backbone as net
import rtm_rounding_backbone_inputs as pack
from rtm_carry_online_budget_confirmation_source_frontier import store_results
from rtm_rounding_backbone_verify import verify

score = pack.score
data = score.data
DEST = pack.DEST.with_name("rtm-autoresearch-5777-rounding-backbone-score.json")
NAMES = ("qwen", "gemma")
ARMS = (*net.ARMS, "silent", "relation", "plain", "off", *pack.exp.ARMS[:8])
LOCK = "e3d67e9e5e0a3b68b476d4a6f799a0bc3dc484e7"
INPUTS = "b46d8a7d605e3160ad6e2c99653c2494639843f5accb6c0db200789a36e2ae0e"
HASHES = (
    "c0ca395ead4e3bc589277688021f426eb6bb0d565c16a75048d595941a07fa22",
    "5d86a52b9fde0a7a8c49a15a656c69a932c24f6a83ced32d7fdd6497b4460048",
)
KEYS = (
    "run",
    "registration",
    "lock",
    "inputs",
    "hashes",
    "names",
    "arms",
    "columns",
    "seeds",
    "families",
)
N = net.NTEST
START = net.NTRAIN
CLEAN = slice(START, START + N)
BAD = slice(START + N, START + 2 * N)
RESTORED = slice(START + 2 * N, START + 3 * N)


def load_all():
    u = data.base.pred.locked(pack.DEST, INPUTS)
    assert u["registration"] == net.REG
    assert net.digest(pack.DEST.with_suffix(".npz")) == net.INPUT
    models = []
    for name, sha in zip(NAMES, HASHES, strict=True):
        path = DEST.with_name(f"rtm-autoresearch-{net.RUN[name]}-rounding-{name}.json")
        v = data.base.pred.locked(path, sha)
        assert tuple(v["arms"]) == net.ARMS and v["name"] == name
        assert v["inputs"] == net.INPUT and v["registration"] == net.REG
        verify(u, v)
        np.testing.assert_array_equal(
            v["silentChoices"], net.decide(v["silent"], u["costs"])
        )
        # The same calibrated head sees exactly zero when either channel is absent.
        null = v["coef"][:, 0]
        shift = null[:, 0] - (
            v["trainCenter"][:, 0] / v["trainScale"][:, 0] * null[:, 1:]
        ).sum(1)
        np.testing.assert_allclose(
            v["silent"],
            net.sigmoid(u["logits"][:, :, 0] + shift[:, None]),
            atol=1e-10,
            rtol=0,
        )
        models.append(combine(u, v))
    return u, np.stack(models)


def combine(u, v):
    p = v["probabilities"]
    estimator = np.broadcast_to(u["direct"].T, (len(p), len(p[0]), 8))
    probs = np.concatenate(
        [p, v["silent"][..., None], net.sigmoid(u["logits"]), estimator], axis=2
    )
    if probs.shape != (3, net.NROWS, len(ARMS)):
        raise ValueError("Unexpected arm count")
    return probs.transpose(0, 2, 1)


def sampling_error(loss):
    diff = loss - loss[:, :, :1]
    blocks = diff.reshape(*diff.shape[:-1], 4, data.N)
    se = (blocks.var(axis=-1, ddof=1).sum(-1) / data.N) ** 0.5 / 4
    return diff.mean(axis=-1), se


def gate(gain, restore, changed):
    return (gain[..., 1:] >= 0.001).all(-1) & restore & changed


def report():
    u, prob = load_all()
    choices = net.decide(prob, u["costs"])
    restored = (
        np.max(np.abs(prob[..., CLEAN] - prob[..., RESTORED]), axis=(-2, -1)) <= 1e-8
    )
    restored &= (choices[..., CLEAN] == choices[..., RESTORED]).all(axis=(-2, -1))
    shifts = (np.abs(prob[..., CLEAN] - prob[..., BAD]) > 1e-8).sum(-1)
    changed = shifts[..., 0] > 0
    # Opening the withheld rates happens after archive integrity checks.
    rng = np.random.default_rng(577402)
    path = data.schedule(rng, data.N)
    x = data.observe(rng, path[:, :32], data.signatures())
    np.testing.assert_array_equal(x, u["x"][CLEAN])
    bad, corrected = data.revision(x)
    np.testing.assert_array_equal(bad, u["x"][BAD])
    np.testing.assert_array_equal(corrected, u["x"][RESTORED])
    np.testing.assert_allclose(
        data.direct(x), u["direct"][:, CLEAN], atol=1e-12, rtol=0
    )
    costs, _ = score.completed_costs()
    np.testing.assert_allclose(costs[..., 0], u["costs"], rtol=0, atol=1e-12)
    obs, ideal = score.metrics(
        costs, path[:, 32], prob[..., CLEAN], choices[..., CLEAN], choices[..., BAD]
    )
    family = score.by_type(obs, data.N).mean(-2)
    means = family.mean(-2)
    gain, se = sampling_error(obs[..., 0])
    np.testing.assert_allclose(
        gain, means[..., 0] - means[:, :, :1, 0], atol=1e-12, rtol=0
    )
    passed = gate(gain, restored, changed)
    switches = (choices[..., CLEAN] != choices[:, :, 0:1, CLEAN]).sum(-1)
    return (
        {
            "run": 5777,
            "registration": net.REG,
            "lock": LOCK,
            "inputs": INPUTS,
            "hashes": HASHES,
            "names": NAMES,
            "columns": score.COLS,
            "arms": ARMS,
            "seeds": pack.exp.SEEDS,
            "families": data.FAMILIES,
            "ideal": float(ideal.mean()),
            "overall": means.tolist(),
            "gain": gain.tolist(),
            "pairedSE": se.tolist(),
            "switches": switches.tolist(),
            "passed": passed.tolist(),
            "restored": restored.tolist(),
            "changed": changed.tolist(),
            "axes": "overall=backbone,seed,arm,column; byFamily=backbone,seed,arm,family,column; gain=control loss minus hidden loss; switches=policy differs from hidden; obs=backbone,seed,arm,history,column",
        },
        {
            "obs": obs,
            "rates": path[:, 32],
            "path": path,
            "ideal": ideal,
            "means": means,
            "byFamily": family,
            "gain": gain,
            "pairedSE": se,
            "switches": switches,
            "choices": choices[..., CLEAN],
            "probabilities": prob[..., CLEAN],
            "costs": costs,
            "restored": restored,
            "shifts": shifts,
            "passed": passed,
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(*report(), DEST, KEYS)
