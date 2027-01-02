"""R2153. Replay all stopping policies with the identical relation-off forecast."""

import sys

import numpy as np
import rtm_carry_online_current_utility_fit as fit
import torch

data = fit.data
model = fit.model
trial = data.trial
NAMES = (*fit.NAMES, "error", "fourth", "none")
PATH = fit.PATH.with_name("rtm-autoresearch-2153-decisions.npz")
DELAY = "ca41e1ebee0cc4ed060e40172c99c5251c5497922d5450c458cf161bf8648891"


def validate(
    lock,
    *,
    output=fit.PATH,
    weights_path=fit.WEIGHTS,
    loader=fit.load,
    error_anchor=False,
):
    assert model.sha(output) == lock
    with np.load(output) as f, np.load(weights_path) as w:
        assert str(f["weights"]) == model.sha(weights_path)
        assert tuple(f["names"]) == fit.NAMES and tuple(w["names"]) == fit.FIT
        assert str(f["source"]) == str(w["source"])
        _, x, _, cut = loader(str(w["source"]))
        assert float(w["cut"]) == cut and float(w["scale"]) > 0
        assert str(w["prompt"]) == model.net.base.PROMPT
        np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
        np.testing.assert_array_equal(w["schedule"], model.order().numpy())
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        for k in fit.FIT:
            assert w[k].size == {"mlp": 127, "constant": 1}.get(k, 128)
            assert w[k + "_loss"].shape == (256,) and np.isfinite(w[k + "_loss"]).all()
        raw = f["scores"]
        assert raw.shape == (5, 384, 9, 8) and np.isfinite(raw).all()
        assert not raw[-1].any()
        z = model.write(x.reshape(-1, 2, 8), torch.from_numpy(w["direct"]))
        a = z[..., 0] * z[..., 1]
        diff = a[:, ::2] - a[:, 1::2]
        np.testing.assert_allclose(
            raw[1].ravel(), (diff[:, 3] - diff.mean(-1)).numpy(), atol=1e-10, rtol=0
        )
        for j, k in ((2, "mlp"), (3, "constant")):
            other = fit.scores(None, x, k, torch.from_numpy(w[k]))
            np.testing.assert_allclose(raw[j], other.numpy(), rtol=0, atol=1e-12)
        choices = f["choices"]
        value = x.numpy()[..., 0, 5] if error_anchor else x.numpy()[..., 1, 7]
        v = np.log((value + 1e-5) / (cut + 1e-5)) + 2 * np.tanh(raw)
        hit = v >= 0
        np.testing.assert_array_equal(
            choices, np.where(hit.any(-1), hit.argmax(-1), -1)
        )
    return choices, v


def prepare(lock):
    choices, v = validate(lock)
    assert model.sha(trial.PATH) == DELAY
    with np.load(trial.PATH) as f:
        np.testing.assert_array_equal(choices[-1], f["choices"][3])
        full = np.concatenate([choices, f["choices"][-3:]])
        ref = f["forecast"][-1, 3:]
    with np.load(data.inputs.PATH) as g:
        idx, steps, flips, stats = (
            g["test_" + k] for k in ("idx", "steps", "flips", "stats")
        )
    trial.select.validate_policy(full, v, flips, NAMES)
    trial.mapping(idx, steps, flips, len(stats))
    doc = trial.apply(stats[None, :, :, 2], idx, full, steps, flips)
    np.testing.assert_allclose(doc["forecast"][0, -4:], ref, atol=1e-12, rtol=0)
    audit = data.inputs.twin.prior.prefix.audit
    for forecast in doc["forecast"][0]:
        assert audit(forecast, steps, flips)[1] < 1e-10
    return {
        "source": np.array(lock),
        "names": np.array(NAMES),
        "flips": flips,
        "steps": steps,
        "choices": full,
        **doc,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
