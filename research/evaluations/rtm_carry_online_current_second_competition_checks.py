"""R3210. Utility gradients, matched interventions and pair schedules."""

import json

import numpy as np
import rtm_carry_online_current_second_allocation_checks as prev
import rtm_carry_online_current_second_competition as trial
import torch

fit = trial.fit


def check():
    rng = np.random.default_rng(321003)
    z = torch.tensor(rng.normal(size=(2, 9)), requires_grad=True)
    r = torch.tensor(rng.normal(size=(2, 9)))
    obj = fit.loss(z, r)
    grad = torch.autograd.grad(obj, z)[0].numpy()
    ref = np.zeros((2, 9))
    cost = 0
    for a in range(9):
        for b in range(9):
            pair = z.detach().numpy()[[0, 1], [a, b]]
            p = np.exp(2 * pair)
            p /= p.sum()
            w = float(fit.W[a] * fit.W[b])
            cost -= w * (float(r[0, a]) * p[0] + float(r[1, b]) * p[1])
            change = -2 * w * p.prod() * float(r[0, a] - r[1, b])
            ref[0, a] += change
            ref[1, b] -= change
    np.testing.assert_allclose(grad, ref, atol=1e-14, rtol=0)
    assert abs(float(obj.detach()) - cost) < 1e-14
    torch.testing.assert_close(obj, fit.loss(z.flip(0), r.flip(0)))
    with np.load(fit.PATH) as f:
        for epoch in f["order"].reshape(4, 128):
            np.testing.assert_array_equal(np.sort(epoch), np.arange(128))
            np.testing.assert_array_equal(epoch // 32, np.arange(128) // 32)
        for k in fit.old.FIT:
            assert f["loss_" + k].shape == (256,) and np.isfinite(f["loss_" + k]).all()
    out = json.loads(
        fit.PATH.with_name("rtm-autoresearch-3210-second-competition.json").read_text()
    )
    prev.verify(out)
    raw = trial.load(out["scores"])
    with np.load(fit.old.base.PATH) as f:
        e = f["x"][:, 1, 3][f["index"][..., -1]]
    for i, n in enumerate(out["trials"]):
        row = out["audit"][str(n)]
        ids = np.asarray(row["ids"])
        m = np.array(row["marginal"])
        for k in trial.pair.KINDS:
            z = np.log(e[i] + 1e-5) + 2 * np.tanh(raw[k][i])
            other = ids.reshape(-1, 2)[:, ::-1].ravel()
            dist = z[:, ids, :, None] - z[:, other, None, :]
            prob = ((dist > 0) + 0.5 * (dist == 0)) @ trial.pair.W
            np.testing.assert_array_equal(m[:, out["names"].index(k)], prob)
    print("gradients, four epochs and five model routes verified")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
