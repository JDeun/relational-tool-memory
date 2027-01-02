"""R982. Train the R911 direct controls on within-request contrasts."""

import json

import numpy as np
import rtm_aligned_evidence as aligned
import torch

b, trial, root, direct = aligned.b, aligned.trial, aligned.root, aligned.direct
path = root / "rtm-autoresearch-982-forecasts.json.gz"
bundle = root / "rtm-autoresearch-982-inputs.json.gz"
SOURCE = "d417441e8b3df6e716a5f37d24497a31ff9ccffacfab23bf3b93b78fab97657b"


def inputs():
    original = aligned.original()
    archive = b.fresh.read(aligned.path)
    assert trial.digest(archive) == SOURCE and archive["source"] == direct.DIGEST
    rows = []
    for row, other in zip(original["sets"], archive["sets"], strict=True):
        assert row["version"] == other["version"]
        rows.append(row | {"before": other["before"]})
    assert all(set(row) == {"x", "before", "version"} for row in rows[4:])
    return original | {"run": 982, "sets": rows, "source": SOURCE}


def predictions(data):
    x = np.asarray([r["x"] for r in data["sets"][4:]]).reshape(3, 128, 64, 3, 2)
    original = aligned.original()
    old, history = direct.controls(original, x)
    assert (
        history
        == json.loads((root / "rtm-autoresearch-911-mixture.json").read_bytes())[
            "training"
        ]
    )
    new, weights = direct.controls(data, x)
    np.testing.assert_array_equal(old["constant"], new["constant"])
    base = x[..., 1].sum(-1)
    all_p = {
        "removed": base,
        **old,
        "alignedLinear": new["linear"],
        "alignedBilinear": new["bilinear"],
    }
    for p in all_p.values():
        assert 0 <= p.min() <= p.max() <= 1
    return {
        "run": 982,
        "inputs": trial.digest(data),
        "training": weights,
        "predictions": {k: v.tolist() for k, v in all_p.items()},
    }


def prepare():
    assert not bundle.exists() and not path.exists()
    data = inputs()
    output = predictions(data)
    b.fresh.write(bundle, data)
    b.fresh.write(path, output)
    print(output["inputs"], trial.digest(output), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    prepare()
