"""R973. Match the effective penalty and evaluate transfer to stable environments."""

from unittest.mock import patch

import numpy as np
import rtm_cause_mixture_score as direct
import rtm_retention_temporal_score as temporal
import torch

model = temporal.model
b, trial = model.b, model.trial
path = trial.root / "rtm-autoresearch-973-forecasts.json.gz"
METHODS = ("history", "current", "single", "constant")


def sparse(p, kind):
    x = p.new_zeros((*p.shape[:-1], 9))
    x[..., 0] = 1
    if kind == "single":
        x[..., 1:3] = p[..., 1:]
    else:
        assert kind == "constant"
    return x


def prepare():
    assert not path.exists()
    trained = b.fresh.read(model.path)
    assert trial.trial.digest(trained) == temporal.DIGEST
    historical = b.fresh.read(trial.root / "rtm-autoresearch-911-inputs.json.gz")
    assert direct.trial.digest(historical) == direct.DIGEST
    transfer = torch.tensor(
        [item["x"] for item in historical["sets"][4:]], dtype=torch.float64
    ).reshape(3, 128, 64, 3, 2)
    entries, key = trial.load()
    frozen = b.fresh.read(model.prior.split.archive)
    assert trial.trial.digest(frozen) == model.prior.DIGEST
    dev = torch.tensor(
        np.stack(
            [
                np.asarray(frozen["joint"][str(v)])[entries[str(v)]["matched"], 1]
                for v in trial.versions
            ]
        )
    )
    train = trained["training"]
    outputs = {}
    for name in METHODS:
        if name in ("history", "current"):
            w = torch.tensor(trained["outputs"][name]["matrix"], dtype=torch.float64)
            history = name == "history"
            values = model.predict(dev, w, history)
            np.testing.assert_allclose(
                values.numpy(),
                trained["outputs"][name]["predictions"],
                atol=1e-12,
                rtol=0,
            )
            out = model.predict(transfer, w, history)
        else:
            with patch.object(model, "features", sparse):
                w, record = model.fit(
                    torch.tensor(train["mass"], dtype=torch.float64),
                    torch.tensor(train["labels"]),
                    name,
                )
                assert record["excluded"] == 0
                values = model.predict(dev, w, name)
                out = model.predict(transfer, w, name)
            assert not torch.count_nonzero(w[3 if name == "single" else 1 :])
        outputs[name] = {
            "matrix": w.tolist(),
            "dev": values.tolist(),
            "transfer": out[..., 3].tolist(),
        }
    data = {
        "run": 973,
        "dev": key,
        "transfer": direct.DIGEST,
        "training": temporal.DIGEST,
        "outputs": outputs,
    }
    b.fresh.write(path, data)
    print(trial.trial.digest(data), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare()
