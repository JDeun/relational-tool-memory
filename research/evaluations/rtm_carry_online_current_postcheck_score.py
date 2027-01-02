"""R2195. Evaluate influence after confirmation with a common lookup budget."""

import json
import sys

import numpy as np
import rtm_carry_online_current_postcheck_fit as fit
import torch

data = fit.data
model = data.model
previous = data.evidence.previous
review = previous.review
NAMES = (*fit.NAMES, "odds", "none")


def validate(lock):
    assert model.sha(fit.PATH) == lock
    with np.load(fit.PATH) as f, np.load(fit.WEIGHTS) as w:
        assert str(f["weights"]) == model.sha(fit.WEIGHTS)
        assert tuple(f["names"]) == fit.NAMES and tuple(w["names"]) == fit.FIT
        source = str(w["source"])
        assert str(f["source"]) == source
        d = data.load(source)
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        np.testing.assert_array_equal(w["schedule"], model.order().numpy())
        assert str(w["prompt"]) == model.net.base.PROMPT and float(w["scale"]) > 0
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        for k in fit.FIT:
            assert w[k].size == {"constant": 1, "mlp": 127}.get(k, 128)
            assert w[k + "_loss"].shape == (256,) and np.isfinite(w[k + "_loss"]).all()
        s, q = f["scores"], f["forecast"]
        assert s.shape == q.shape == (6, 384, 9, 64) and np.isfinite(s).all()
        use = d["test_use"]
        assert not s[:, ~use].any() and not s[4].any()
        x = torch.from_numpy(d["test_x"][use])
        z = model.write(x, torch.from_numpy(w["direct"]))
        prod = z[..., 0] * z[..., 1]
        diff = prod[:, ::2] - prod[:, 1::2]
        np.testing.assert_allclose(
            s[1][use], (diff[:, 3] - diff.mean(-1)).numpy(), atol=1e-10, rtol=0
        )
        for j, k in ((2, "mlp"), (3, "constant")):
            ref = data.fit.scores(None, x, k, torch.from_numpy(w[k]))
            np.testing.assert_allclose(s[j][use], ref.numpy(), atol=1e-10, rtol=0)
    keep, base = d["test_keep"], d["test_base"]
    saved = data.evidence.archive()
    np.testing.assert_array_equal(keep, saved["forecast"][1, 0])
    np.testing.assert_array_equal(base, saved["base"])
    np.testing.assert_array_equal(q[4], keep)
    np.testing.assert_allclose(
        q, np.clip(keep + np.tanh(s) * (keep - base), 0.0, 1.0), rtol=0, atol=1e-12
    )
    with np.load(data.trial.inputs.PATH) as f:
        for a in (s, q):
            for arr in a:
                assert (
                    data.trial.inputs.twin.prior.prefix.audit(
                        arr, f["test_steps"], f["test_flips"]
                    )[1]
                    < 1e-10
                )
    with np.load(data.evidence.PATH) as f:
        ratio = f["forecast"][1, 0]
    return source, np.concatenate((q, ratio[None], base[None])), s[0], use


def gates(rows):
    return {
        "overall": all(rows[k]["all"]["bounds"][0] > 0 for k in NAMES[1:-1]),
        "return": rows["relationOff"]["returnedRule"]["bounds"][0] > 0,
        "protected": all(rows["none"][k]["mean"] >= 0 for k in previous.PROTECT),
    }


def report(lock):
    source, p, s, use = validate(lock)
    risk, masks = review.previous.risks(p)
    draws = review.paired.draws()
    rows = {
        k: {
            phase: review.paired.estimate(risk[i] - risk[0], draws, masks[phase])
            for phase in previous.PHASES
        }
        for i, k in enumerate(NAMES)
        if i
    }
    checks = gates(rows)
    w = review.select.WEIGHT
    possible = use & (abs(p[4] - p[-1]) > 1e-12)

    def share(mask):
        return float(
            ((possible & mask).sum(-1) @ w).sum() / (possible.sum(-1) @ w).sum()
        )

    return {
        "run": 2195,
        "source": lock,
        "inputs": source,
        "weights": model.sha(fit.WEIGHTS),
        "names": list(NAMES),
        "draws": len(draws),
        "readRows": int(use.sum()),
        "amplified": share(s > 1e-12),
        "attenuated": share(s < -1e-12),
        "brier": risk.mean((1, 2, 3)).tolist(),
        "primary": rows,
        "gates": checks,
        "pass": all(checks.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
