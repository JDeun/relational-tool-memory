"""R1600. Time the direct write, excluding shared observation and filtering work."""

import json
import platform
from time import perf_counter

import numpy as np
import rtm_carry_utility_score as score
import torch

study = score.study


def measure():
    data, x = study.timing.read()
    table = study.train.load(study.blocks.PATH, "cpu")
    prev, now = study.train.fit.base.inputs(data["sets"][4:], "cpu")
    fn = study.blocks.direct.replay.direct.full.score.base.bilinear
    doc = score.b.fresh.read(study.PATH)
    assert study.timing.digest(doc) == score.LOCK
    ref = doc["training"][study.PRIMARY]
    w = torch.tensor(ref["matrix"], dtype=torch.float32)
    rotate = study.train.fit.base.rotate

    def read():
        return torch.cat(
            [
                fn(*rotate(a, b), w).reshape(-1, 3)
                for a, b in zip(prev.split(32), now.split(32), strict=True)
            ]
        )

    expected = study.train.fit.base.predict(fn, prev, now, w)[1]
    torch.testing.assert_close(read(), expected, rtol=0, atol=1e-7)
    history = []
    for _ in range(6):
        start = perf_counter()
        matrix, loss = study.train.train(data["sets"][:4], fn, "cpu", table, "weighted")
        trained = perf_counter()
        signals = read()
        end = perf_counter()
        assert loss == ref["loss"] and torch.equal(w, matrix)
        torch.testing.assert_close(signals, expected, rtol=0, atol=1e-7)
        history.append([trained - start, end - trained])
    return {
        "run": 1600,
        "parent": score.LOCK,
        "device": platform.machine(),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "examples": len(x),
        "batch": 32,
        "steps": 64,
        "secondsTrainRead": history[1:],
        "median": np.median(history[1:], axis=0).tolist(),
        "maxBatchedError": float((signals - expected).abs().max()),
        "lmBatches": {"train": 128, "read": 1536, "check": 768, "promptsPerBatch": 96},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(measure(), sort_keys=True, indent=2))
