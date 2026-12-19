"""R1639. Validate all three transfers and freeze their forecasts before scoring."""

from pathlib import Path

import numpy as np
import rtm_carry_rollout_runtime as runtime
import rtm_carry_rollout_transfer as source
import torch

trial, b = source.trial, source.b
PATH = source.root / "rtm-autoresearch-1639-internal.json.gz"
CONTROL = "71cd57dc44d9a447135c9a7bfb30f9702f5a888c47c19d813baabb79c01849e0"


def verify(m, p, reference, u):
    assert p["run"] == 1639 and p["model"] == m and p["inputs"] == runtime.HELD
    assert (
        reference["run"] == 1114
        and reference["model"] == m
        and reference["inputs"] == trial.TRAIN
    )
    assert p["report"] == reference["report"] and p["trained"] == runtime.FROZEN[m]
    assert p["orientation"] == u.tolist() and p["matrix"] == reference["matrix"]
    assert p["trainSeconds"] == 0 and p["loss"] == []
    assert p["times"] == list(runtime.TIMES) and p["checkRows"] == 3072
    assert 0 < p["readSeconds"] < np.inf and p["peakBytes"] > 0
    z = p["checks"]
    assert set(z) == {"withdraw", "restore", "remove", "first", "currentOnly", "rotate"}
    assert all(0 <= delta <= 1e-6 for delta in z.values())
    metrics = list(p["ordinary"].values())
    assert sum(v["cases"] for v in metrics) == 612 and all(
        v["maxLogitDelta"] == 0 for v in metrics
    )
    ref, learned = [
        np.asarray(p["predictions"][k], float) for k in ("frozen", "learned")
    ]
    assert ref.shape == learned.shape == (24576, 3)
    s = torch.from_numpy(learned - ref)
    assert s.isfinite().all() and s[::64].abs().max().item() == z["first"] == 0.0
    return s


def prepare(folder):
    paths = {m: folder / f"rtm-autoresearch-1639-{m}.json.gz" for m in runtime.FROZEN}
    assert len(paths) == 3 and all(p.is_file() for p in paths.values())
    data = b.fresh.read(source.INPUT)
    runtime.verify(data)
    control = b.fresh.read(source.DIRECT)
    assert trial.digest(control) == CONTROL and control["inputs"] == runtime.HELD
    a, c = trial.canonical.update.fit.inputs(data["sets"], "cpu")
    u = trial.canonical.update.direction(a, c)
    x = torch.tensor([v["x"] for v in data["sets"]], dtype=torch.float64).reshape(
        -1, 3, 2
    )
    np.testing.assert_allclose(
        control["predictions"]["removed"],
        x[..., 1].sum(-1).reshape(3, 128, 64),
        atol=1e-12,
        rtol=0,
    )
    preds, meta = {}, {}
    for m, path in paths.items():
        frozen = source.root / f"rtm-autoresearch-1114-{m}.json.gz"
        assert b.decoder.sha256_file(frozen) == runtime.FROZEN[m]
        raw = b.fresh.read(path)
        s = verify(m, raw, b.fresh.read(frozen), u)
        trial.add_modes(preds, m, x, s, u)
        meta[m] = {
            k: raw[k] for k in ("trained", "readSeconds", "peakBytes", "checks")
        } | {"nonzeroRows": int(s.any(-1).sum()), "sha256": b.decoder.sha256_file(path)}
    assert len(preds) == 9
    return {
        "run": 1639,
        "inputs": runtime.HELD,
        "direct": CONTROL,
        "models": meta,
        "predictions": preds,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    source.store(PATH, prepare(Path(source.root)))
