"""R974. Change only the training mixture by adding unchanged environments."""

from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import rtm_retention_stability_score as previous
import torch

study = previous.study
model, trial, b = study.model, study.trial, study.b
plan = model.plan
path = trial.root / "rtm-autoresearch-974-forecasts.json.gz"


def training():
    trained = b.fresh.read(model.path)
    assert trial.trial.digest(trained) == study.temporal.DIGEST
    doc, key = plan.run.published()
    assert key == trained["train"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    examples = []
    for i, v in enumerate(plan.run.versions):
        e = doc["entries"][str(v)]
        with plan.run.twins.active(v):
            for j, inputs in enumerate(
                plan.select.initial_states(weights, e, i, [True] * 32, 2)
            ):
                if j < 16 or not e["matched"][j]:
                    continue
                _, joint = plan.lane(*inputs)
                np.testing.assert_allclose(
                    joint[:, :, 1].sum(-1), e["cells"][j]["all"], atol=1e-10, rtol=0
                )
                assert not np.asarray(doc["audit"][str(v)][j]["phase"]).any()
                examples.append(joint.sum(-1))
        print(v, len(examples), flush=True)
    assert len(examples) == 64
    np.testing.assert_array_equal(examples[:32], examples[32:])
    x = torch.from_numpy(np.concatenate([trained["training"]["mass"], examples]))
    y = torch.cat(
        [
            torch.tensor(trained["training"]["labels"]),
            torch.zeros((64, 64), dtype=torch.long),
        ]
    )
    assert x.shape == (128, 64, 3)
    return x, y


def prepare(
    run=974,
    destination=path,
    inputs=training,
    fit=model.fit,
    previous_digest=previous.DIGEST,
):
    assert not destination.exists()
    x, y = inputs()
    old = b.fresh.read(study.path)
    assert trial.trial.digest(old) == previous.DIGEST
    historical = b.fresh.read(trial.root / "rtm-autoresearch-911-inputs.json.gz")
    assert study.direct.trial.digest(historical) == study.direct.DIGEST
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
    outputs = {}
    for name in study.METHODS:
        sparse = name in ("constant", "single")
        kind = name if sparse else name == "history"
        with patch.object(model, "features", study.sparse) if sparse else nullcontext():
            w, record = fit(x, y, kind)
            assert record["excluded"] == 0
            values = model.predict(dev, w, kind)
            out = model.predict(transfer, w, kind)
        outputs[name] = record | {
            "dev": values.tolist(),
            "transfer": out[..., 3].tolist(),
        }
    data = {
        "run": run,
        "dev": key,
        "transfer": study.direct.DIGEST,
        "previous": previous_digest,
        "training": {
            ("mass" if run == 974 else "joint"): x.tolist(),
            "labels": y.tolist(),
        },
        "outputs": outputs,
    }
    b.fresh.write(destination, data)
    print(trial.trial.digest(data), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare()
