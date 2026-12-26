"""R1695. Omit the last observed verification in each cross-fitted training prefix."""

import json
from time import perf_counter

import numpy as np
import rtm_trust_cause_last as last
import torch

seal = last.seal
PATH = seal.root / "rtm-autoresearch-1695-inputs.npz"
TIMES = seal.root / "rtm-autoresearch-1695-times.json"
HELD = "ec7eb24b92b82fdd3d091b2c127e5317ef12121dc3083cbdf1025d5b3059b661"


def prepare():
    data = seal.fixed.direct.data
    source = data.source
    run = source.plan.run
    train = seal.b.fresh.read(data.PATH)
    assert seal.digest(train) == seal.fixed.direct.SOURCE
    archive, key = run.published()
    visible, phase, prior = source.prior.teacher.pairing()
    assert prior == key == train["training"]
    ref = 2 * np.asarray(train["train"]["x"])[..., 8:].reshape(2, 8, 8, 64, 4, 2)
    without = np.full_like(ref, np.nan)
    latest = np.full(ref.shape[:-2], -2, dtype=int)
    weights = seal.b.decoder.RevisionWeights.load(seal.b.decoder.plan.WEIGHTS)
    select = source.plan.select
    start = perf_counter()
    for i, v in enumerate(run.versions):
        h = data.schedule(phase, i % 4)
        assert train["folds"][i] == {
            "run": v,
            "omit": i % 4,
            "schedule": data.digest(h.tolist()),
        }
        entry = archive["entries"][str(v)]
        pos = [0, 0]
        with run.twins.active(v):
            for j, (initial, rows, ledger) in enumerate(
                select.initial_states(weights, entry, i, [True] * 32, 2)
            ):
                if not entry["matched"][j]:
                    continue
                model = select.state(initial)
                args = (
                    (model.fixed + model.waiting).numpy(),
                    model.entry.sum(0)[0].numpy(),
                    [(a.numpy(), c.numpy(), p, r) for a, c, p, r in rows],
                    model.error,
                )
                group = j // 16
                index = (group, i, pos[group])
                latest[index], without[index] = last.replay(
                    args, ledger, h[3:4], ref[index], verify=True
                )
                pos[group] += 1
        assert pos == [8, 8]
        print(v, pos, flush=True)
    seconds = perf_counter() - start
    assert (latest >= -1).all() and (latest[..., 0] == -1).all()
    assert np.isfinite(without).all() and without.min() >= 0
    np.testing.assert_allclose(without[latest < 0], ref[latest < 0], atol=1e-10, rtol=0)
    without[latest < 0] = ref[latest < 0]
    for x in (latest, without):
        pair = x.reshape(2, 2, 4, 8, *x.shape[3:])
        np.testing.assert_allclose(
            pair[:, 0][~visible], pair[:, 1][~visible], atol=1e-10, rtol=0
        )
    return {
        "latest": latest.reshape(128, 64),
        "without": without.reshape(128, 64, 4, 2),
        "training": np.array(seal.fixed.direct.SOURCE),
        "teacher": np.array(key),
    }, seconds


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert seal.sha(last.PATH) == HELD and seal.sha(last.net.PATH) == last.LOCK
    doc, elapsed = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(
                {"run": 1695, "source": seal.sha(PATH), "seconds": elapsed}, f, indent=2
            )
            f.write("\n")
    print(seal.sha(PATH), elapsed, int((doc["latest"] < 0).sum()))
