"""R2192. Pair the selected episode with updated relations after confirmation."""

import numpy as np
import rtm_carry_online_current_anchor_fit as anchor
import rtm_carry_online_current_evidence as evidence
import torch

model = evidence.model
trial = evidence.trial
mix = trial.mix
fit = trial.run.fit
PATH = evidence.PATH.with_name("rtm-autoresearch-2192-postcheck.npz")
POST = "58c0f0c63feef98071ce3da41706cfda21a4965a020d0ed8dd3e8ff7bc6821c5"
REWARD = "2384abc0453f9606df8b2388bd7c03e596c8e74ee34e5eb3a442bfe5bd91ce21"


def select(x, cut, steps, flips):
    hit = x[..., 0, 5] >= cut
    choices = np.where(hit.any(-1), hit.argmax(-1), -1)
    start = np.where(choices >= 0, steps[np.arange(len(x))[:, None], choices], 64)
    wrong = (choices >= 0) & (((flips >> choices.clip(min=0)) & 1) != 0)
    lag = np.arange(64) - start[..., None] - 2
    return choices, lag, wrong


def features(x, choices, lag, wrong, p, q, u, recovered):
    use = (lag >= 0) & ~wrong[..., None]
    idx = (np.arange(len(x))[:, None], np.arange(9), choices.clip(min=0))
    episode = x[idx][..., 0, :]
    a = np.clip(u, 1e-12, 1 - 1e-12)
    z = np.log(a) - np.log1p(-a)
    ref = np.where(lag == 0, z, 0.0).sum(-1, keepdims=True)
    relation = np.stack(
        [np.ones_like(p), p, q, q - p, u, np.tanh(z - ref), lag / 63, recovered],
        axis=-1,
    )
    full = np.stack(
        [np.broadcast_to(episode[..., None, :], relation.shape), relation], axis=-2
    )
    v = np.where(use[..., None, None], full, 0.0)
    assert abs(v).max() < 1 + 1e-9
    return v, use


def train_paths(steps, flips, choices, lag, wrong):
    p, q, u = np.zeros((3, len(steps), 9, 64))
    prior = mix.priors()[-1]
    for i, (args, slots, bits) in enumerate(trial.inputs.timeline.training_rows()):
        np.testing.assert_array_equal(args[3], steps[i])
        original = int(bits @ (1 << np.arange(8)))
        tree = mix.tree.tree(args, slots)
        main = mix.integrate(tree, steps[i, None], prior[None])[0]
        p[i], branches = trial.paths(tree, main, 0, steps[i], original, flips[i], prior)
        prob, yes, no = evidence.posterior(
            tree, 0, steps[i], original ^ flips[i], prior
        )
        idx = (np.arange(9), choices[i].clip(min=0))
        active = lag[i] >= 0
        u[i] = np.where(active, prob[idx], 0)
        q[i] = np.where(active, branches[1][idx], p[i])
        ref = np.where(wrong[i, :, None], no[idx], yes[idx])
        np.testing.assert_allclose(
            q[i], np.where(active, ref, p[i]), rtol=0, atol=1e-10
        )
        if (i + 1) % 32 == 0:
            print("training paths", i + 1, flush=True)
    return p, q, u


def prepare():
    x, test, _, cut = anchor.load(REWARD)
    assert model.sha(evidence.PATH) == POST
    saved = evidence.archive()
    result = {
        "source": np.array(POST),
        "reward": np.array(REWARD),
        "cut": np.array(cut),
    }
    with np.load(trial.inputs.PATH) as f:
        for key, values in (("", x.numpy()), ("test_", test.numpy())):
            steps, flips = f[key + "steps"], f[key + "flips"]
            recovered = f[key + "stats"][f[key + "idx"][..., 0], :, 0]
            choices, lag, wrong = select(values, cut, steps, flips)
            if not key:
                p, q, u = train_paths(steps, flips, choices, lag, wrong)
            else:
                with np.load(anchor.select.PATH) as g:
                    np.testing.assert_array_equal(choices, g["choices"][4])
                np.testing.assert_array_equal(lag, saved["lag"][1])
                np.testing.assert_array_equal(wrong, saved["wrong"][1])
                p, q = saved["base"], saved["forecast"][1, 0]
                with np.load(evidence.PATH) as g:
                    u = g["u"][1]
            v, use = features(values, choices, lag, wrong, p, q, u, recovered)
            for arr in (v, use.astype(float), p, q):
                assert (
                    trial.inputs.twin.prior.prefix.audit(arr, steps, flips)[1] < 1e-10
                )
            for name, a in (
                ("x", v),
                ("use", use),
                ("base", p),
                ("keep", q),
                ("choices", choices),
            ):
                result[key + name] = a
    return result


def load(lock):
    assert model.sha(PATH) == lock and model.sha(evidence.PATH) == POST
    with np.load(PATH) as f:
        assert str(f["source"]) == POST and str(f["reward"]) == REWARD
        return {k: f[k] for k in f.files}


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
