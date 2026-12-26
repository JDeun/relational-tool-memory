"""R2506–2508. Estimate reference vectors from training histories with frozen writes."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_trust_folded as folded
import torch

fit = folded.fit
model = fit.model
PATH = fit.PATH.with_name("rtm-autoresearch-2508-centers.npz")
READ = ("internal", "direct", "mlp6", "mlp64", "mixed", "permuted", "linearized")
Z = fit.PATH.with_name("rtm-autoresearch-2126-current-inputs.npz")
Z_HASH = "e5c6ca50610bd541a662f19a9ed4ab05bee6359382e9e2cbc84e16d4f89ba38c"


def centers(raw):
    assert raw.shape == (len(READ), 128, 9, 4, 4)
    return np.einsum("ahpti,p->ai", np.tanh(raw), fit.train.W) / (128 * 4)


def run(path):
    assert model.sha(fit.PATH) == folded.SOURCE
    assert model.sha(fit.train.data.PATH) == fit.train.old.SOURCE
    assert model.sha(Z) == Z_HASH
    with np.load(fit.train.data.PATH) as data, np.load(fit.PATH) as f:
        x = torch.from_numpy(data["x"].reshape(-1, 2, 8))
        params = {
            k: torch.from_numpy(f["internal" if k == "linearized" else k]) for k in READ
        }
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    reduced = folded.Folded(reader)
    checks = folded.check(reader, reduced, x, params["internal"])
    assert checks.max() < 1e-8

    def read(net, k):
        return torch.cat([fit.read(net, b, params[k], k) for b in x.split(256)])

    scores = []
    with torch.no_grad():
        for k in READ:
            s = read(reduced if k == "internal" else reader, k)
            if k == "internal":
                diff = folded.maxima(s, read(reader, k))
                assert diff < 1e-8
                print("training equivalence", diff, flush=True)
            assert s.isfinite().all()
            scores.append(s.reshape(128, 9, 4, 4).numpy())
    raw = np.stack(scores)
    assert torch.equal(before, reader.base.net.ordinary())
    model.save(
        PATH,
        {
            "source": np.array(folded.SOURCE),
            "names": np.array(READ),
            "scores": raw,
            "centers": centers(raw),
            "checks": checks,
            "diff": np.array(diff),
            "ordinary": np.array([len(before), 0]),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
