"""R4201-4220. Untie the two direction matrices at matched initial predictions."""

import argparse
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_reward_factor_joint as study
import torch

factor = study.factor
dual = factor.dual
base = factor.exposure
CANDIDATES = (base.prior, factor.candidate("10"), factor.candidate("01"), base)
TIMES = study.ROOT / "rtm-autoresearch-4220-untied-times.json"


def path(arm, seed):
    run = 4201 + 5 * study.ARMS.index(arm) + dual.train.SEEDS.index(seed)
    return study.ROOT / f"rtm-autoresearch-{run}-untied.npz"


def compact(w):
    eye = torch.eye(4, dtype=w.dtype)
    signs = w.new_tensor([1.0, -1.0])
    c = ((eye - 0.25)[:, :, None] * signs).reshape(4, 8)[list(dual.SLOTS)]
    return (w[0] * c[:, None, :]) @ w[1].T


def read(reader, x, w, kind):
    assert reader is None and kind == "direct"
    return (
        (x[:, 0] @ w.permute(1, 0, 2).reshape(8, 16)).reshape(-1, 2, 8)
        * x[:, None, 1, :]
    ).sum(-1)


def verify(x, w):
    z = (x[:, 0] @ w[0]) * (x[:, 1] @ w[1])
    p = z[:, ::2] - z[:, 1::2]
    expected = (p - p.mean(1, keepdim=True))[:, dual.SLOTS]
    actual = read(None, x, compact(w), "direct")
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
    return float((actual - expected).abs().max())


def check():
    gen = torch.Generator().manual_seed(420101)
    x = torch.randn((13, 2, 8), generator=gen, dtype=torch.float64)
    w = torch.randn((2, 8, 8), generator=gen, dtype=torch.float64)
    err = verify(x, w)
    a = compact(w).requires_grad_()
    torch.autograd.gradcheck(lambda u: read(None, x, u, "direct"), (a,))
    for k in (0, 1):
        neutral = x.clone()
        neutral[:, k] = 0
        assert not read(None, neutral, a, "direct").any()
    print("two independent matrices", err)


def fit(arm, candidate, timing):
    batch, locks, features = candidate.prepare()
    x = torch.from_numpy(features["x"].reshape(-1, 2, 8))
    w0 = dual.initial("direct")
    initial = compact(w0)
    train = batch[0][batch[1]].reshape(-1, 2, 8)
    assert train.shape == (32742, 2, 8) and x.shape == (6971, 2, 8)
    start_err = max(verify(x, w0), verify(train, w0))
    for seed in dual.train.SEEDS:
        src = candidate.output(seed)
        with np.load(src) as z:
            np.testing.assert_array_equal(z["batch"], dual.base.batch_key(batch))
            np.testing.assert_array_equal(z["training"], locks)
            conversion = verify(x, torch.from_numpy(z["w_direct"]))
            prior = read(None, x, compact(torch.from_numpy(z["w_direct"])), "direct")
            replay = float(abs(prior.numpy() - z["scores"][1]).max())
            assert replay < 1e-10
            order = z["order"]
        with (
            patch.object(dual.fit, "SEED", seed),
            patch.object(dual.previous, "loss", base.base.loss),
            patch.object(dual, "read", read),
            patch.object(
                dual.model.policy.policy, "initial", lambda kind: initial.clone()
            ),
        ):
            np.testing.assert_array_equal(order, dual.fit.order())
            t = perf_counter()
            weights, losses = dual.previous.optimize(None, batch, "direct")
            elapsed = perf_counter() - t
        w = torch.from_numpy(weights)
        t = perf_counter()
        output = torch.cat([read(None, b, w, "direct") for b in x.split(256)]).numpy()
        duration = perf_counter() - t
        timing[f"{arm}/{seed}"] = [elapsed, duration]
        expected = np.einsum("bi,kij,bj->bk", x[:, 0].numpy(), weights, x[:, 1].numpy())
        np.testing.assert_allclose(output, expected, atol=1e-12, rtol=0)
        for k in (0, 1):
            neutral = x.clone()
            neutral[:, k] = 0
            assert not read(None, neutral, w, "direct").any()
        assert np.isfinite(losses).all() and np.isfinite(output).all()
        doc = {
            "seed": seed,
            "arm": arm,
            "source": study.sha(src),
            "order": order,
            "initial": initial.numpy(),
            "weights": weights,
            "losses": losses,
            "scores": output,
            "audit": np.array(
                [start_err, conversion, replay, abs(output - expected).max()]
            ),
        }
        dual.model.save(path(arm, seed), doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    torch.set_num_threads(4)
    check()
    if not p.parse_args().check:
        timings = {}
        for arm, candidate in zip(study.ARMS, CANDIDATES, strict=True):
            fit(arm, candidate, timings)
        if not TIMES.exists():
            with TIMES.open("x") as f:
                print(
                    json.dumps(timings, sort_keys=True, indent=2, allow_nan=False),
                    file=f,
                )
