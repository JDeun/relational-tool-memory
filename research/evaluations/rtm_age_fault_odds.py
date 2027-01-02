"""R1093. Reweight a currently faulty inspection instead of the noisy slot."""

import numpy as np
import rtm_age_confirm_transfer_score as score
import torch

trial, direct, b, root = score.trial, score.direct, score.b, score.root
digest = trial.digest
PATH = root / "rtm-autoresearch-1093-forecasts.json.gz"
MODES = ("bilinear", "linear", "reverse", "hidden")


def transpose(x):
    # Packed cell order is (00,10,11,01) with two target outcomes per cell.
    return x.reshape(-1, 64, 4, 2)[:, :, [0, 3, 2, 1]].reshape(-1, 64, 8)


def encode(rows):
    raw = np.asarray(rows)
    current = raw[:, :, 8:]
    switched = transpose(current)
    np.testing.assert_array_equal(transpose(switched), current)
    joint = 2 * switched.reshape(-1, 64, 4, 2)[:, :, [0, 3, 1, 2]].reshape(
        -1, 64, 2, 2, 2
    )
    out = np.stack([trial.source.encode(seq) for seq in joint])
    np.testing.assert_array_equal(out[:, :, 8:], switched)
    np.testing.assert_array_equal(out[:, 0, :8], out[:, 0, 8:])
    np.testing.assert_allclose(
        out[:, :, 9::2].sum(-1), raw[:, :, 9::2].sum(-1), rtol=0, atol=1e-12
    )
    return out.tolist()


def prepare():
    doc = b.fresh.read(trial.source.PATH)
    audit = b.fresh.read(trial.PATH)
    assert digest(doc) == trial.source.LOCK and digest(audit) == score.INPUTS
    train = encode(doc["train"]["x"])
    held = {
        k: encode(v["held"]["x"]) for k, v in (("original", doc), ("confirmed", audit))
    }
    outputs = {}
    for mode in MODES:
        data = doc | {
            "train": {
                "x": direct.hide_fault(train).tolist() if mode == "hidden" else train,
                "y": doc["train"]["y"],
            }
        }
        model = (
            direct.old.model.linear if mode == "linear" else direct.old.model.bilinear
        )

        def call(m, d, w, fn=model):
            return fn(m, d, w).sigmoid() - 0.5

        w, loss = direct.fit.fit(data, call, "cpu", mode == "reverse", task=True)
        assert w.isfinite().all() and w.norm() > 0 and np.isfinite(loss).all()
        row = {"matrix": w.tolist(), "loss": loss}
        for name, x in held.items():
            s = trial.transfer(x, mode, row["matrix"])
            row[name] = {
                "s": s.tolist(),
                **{k: v.tolist() for k, v in direct.predict(x, s).items()},
            }
        outputs["fault_" + mode] = row
    return {
        "run": 1093,
        "source": trial.source.LOCK,
        "confirmed": score.INPUTS,
        "training": digest(train),
        "held": {k: digest(v) for k, v in held.items()},
        "outputs": outputs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
