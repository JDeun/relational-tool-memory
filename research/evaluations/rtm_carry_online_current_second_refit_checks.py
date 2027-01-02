"""R3194. Independent posterior rewards, analytic policy gradient and replay checks."""

import json

import numpy as np
import rtm_carry_online_current_second_refit as refit
import torch

fit = refit.fit
train = fit.train


def rewards():
    x, r = fit.load()
    y = train.old.inputs.pair.base.training_targets().numpy()
    with np.load(train.prior.PATH) as a, np.load(train.PATH) as b:
        steps, flips, grid, first = a["steps"], a["flips"], a["grid"], b["first"]
    draws = np.arange(256)
    errors = []
    for i, (args, slots, bits) in enumerate(train.old.inputs.timeline.training_rows()):
        if i not in (0, 17, 43, 82, 109, 127):
            continue
        raw = train.old.mix.tree.tree(args, slots)
        start = steps[i, 5] + 2
        count = 2 ** np.searchsorted(steps[i], np.arange(64), side="right")
        offset = count.cumsum() - count
        original = int(bits @ (1 << np.arange(8)))
        for p, flip in enumerate(flips[i]):
            k = max(range(4), key=lambda j: (grid[i, p, 3, j, 0], j))
            assert k == first[i, p]
            idx = offset + (draws[:, None] ^ original ^ flip) % count
            log, probs = raw[:, idx[:, start:]]
            mass = train.panel.WEIGHTS[:, None] * np.exp(log - log.max(0))
            known = (draws ^ flip) & (1 << k) == 0

            def posterior(mask, weights=mass, q=probs):
                return np.average(q[mask], weights=weights[mask], axis=0)

            a = posterior(known)
            for t, j in enumerate(m for m in range(6) if m != k):
                b = posterior(known & (((draws ^ flip) & (1 << j)) == 0))
                delta = ((a - b) * (a + b - 2 * y[i, start:])).sum()
                errors.append(abs(float(r[i, p, t]) - delta))
    assert len(errors) == 270 and max(errors) < 1e-10
    print("posterior", len(errors), max(errors))
    z = torch.tensor(x[1, :, :, 1, 3].numpy(), requires_grad=True)
    cost = fit.loss(z, r[1])
    g = torch.autograd.grad(cost, z)[0]
    prob = (2 * z.detach()).softmax(-1)
    expected = (
        2 * fit.rank.W[:, None] * prob * ((prob * r[1]).sum(-1, keepdims=True) - r[1])
    )
    torch.testing.assert_close(g, expected, rtol=0, atol=1e-13)
    torch.testing.assert_close(fit.loss(z + 5, r[1]), cost, rtol=0, atol=1e-13)


def check():
    doc = json.loads(
        fit.PATH.with_name("rtm-autoresearch-3194-second-refit.json").read_text()
    )
    assert doc["scores"] == fit.model.sha(fit.PATH)
    with np.load(fit.PATH) as f, np.load(fit.base.PATH) as ref:
        assert f["order"].shape == (256,)
        for half in f["order"].reshape(2, 128):
            np.testing.assert_array_equal(np.sort(half), np.arange(128))
        for kind in fit.FIT:
            assert (
                f["loss_" + kind].shape == (256,)
                and np.isfinite(f["loss_" + kind]).all()
            )
        idx = ref["index"]
        err = ref["x"][:, 1, 3][idx]
        first_by_trial = {n: refit.data.inputs(n)[1] for n in doc["trials"]}
        for k in fit.base.KINDS:
            raw = f[k][idx]
            best = 4 - (np.log(err + 1e-5) + 2 * np.tanh(raw))[..., ::-1].argmax(-1)
            for i, n in enumerate(doc["trials"]):
                choices = np.array(doc["audit"][str(n)]["choices"])
                j = doc["names"].index("error" if k == "relationOff" else k)
                first = first_by_trial[n]
                np.testing.assert_array_equal(
                    choices[:, j], best[i] + (best[i] >= first)
                )
    for tag, values in doc["tests"]["contrasts"].items():
        env, s, a, b = tag.split("/")
        row = doc["five"]["rows"][f"{env}/{s}/all"]["mean"]
        assert abs(row[a] - row[b] - values["mean"]) < 1e-15
    print("36 contrasts and 165888 decisions")


if __name__ == "__main__":
    torch.set_num_threads(1)
    rewards()
    check()
