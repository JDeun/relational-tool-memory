"""R2775. Reuse R2760 weights on the deduplicated five-panel input set."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_pool_reference_score as scoring
import rtm_carry_online_current_verification_regimes as data
import torch

fit = scoring.fit
LOCK = "af51e394d2396ff14f7a8abf6abe0e399775e69590d6d4f8c30d2d35751df400"
PATH = fit.PATH.with_name("rtm-autoresearch-2775-verification-read.npz")


def features():
    rows = []
    keys = []
    for n in data.TRIALS:
        _, _, x, _, key = data.inputs(n)
        rows.append(x.reshape(-1, 2, 8))
        keys.append(key)
    stream = np.concatenate(rows)
    u, idx = np.unique(stream, axis=0, return_inverse=True)
    np.testing.assert_array_equal(u[idx.ravel()], stream)
    return u, idx.reshape(5, 256, 9, 4), np.array(keys)


def run(path):
    assert not PATH.exists()
    scoring.verify(LOCK)
    u, idx, keys = features()
    print("unique", len(u), flush=True)
    reader = fit.model.net.Reader(path)
    before = reader.base.net.ordinary()
    source = scoring.policy.old.score.test
    with np.load(source.PATHS["0.8B"]) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["mixed"])
        assert float(f["scale"]) == reader.scale[False]
    with np.load(fit.PATH) as f:
        refs = torch.from_numpy(f["refs"])
        saved = {k: f[k] for k in fit.FIT}
        rows = torch.from_numpy(u)
        probe = torch.cat(
            [rows[torch.linspace(0, len(u) - 1, 16).long()], refs.reshape(8, 2, 8)]
        )
        checks = np.stack(
            [
                fit.joint.audit(reader, probe, torch.from_numpy(f[k]))
                for k in ("internal", "plainInternal")
            ]
        )
        times = fit.evaluate(reader, rows, refs, saved)
        np.testing.assert_allclose(
            saved["ref_scores"], f["ref_scores"], atol=1e-10, rtol=0
        )
    assert torch.equal(before, reader.base.net.ordinary()) and before.shape == (
        6,
        248320,
    )
    fit.model.save(
        PATH,
        {
            "names": np.array(fit.READ),
            "weights": np.array(LOCK),
            "sources": keys,
            "inputs": u,
            "index": idx,
            "scores": saved["scores"],
            "ref_scores": saved["ref_scores"],
            "checks": checks,
            "seconds": np.array([times[k] for k in fit.READ]),
            "ordinary": np.array([6, 0]),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
