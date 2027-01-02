"""R3513–3519. Rewrite cause coordinates at reply and refresh, with matched calls."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_alignment as alignment
import rtm_carry_online_budget_centroid as earlier
import torch

frozen = earlier.frozen
model = frozen.model
fit = frozen.fit
PATH = earlier.ROOT / "rtm-autoresearch-3519-rewrite.npz"
ARMS = ("fixed", "updated")
STAGES = earlier.STAGES


def build():
    records = earlier.material()
    source = earlier.cause.study.paths(earlier.ROOT)
    with np.load(source[0]) as a, np.load(source[1]) as b:
        index = a["index"]
        idx = b["index"]
        pos = b["positions"]
    with np.load(frozen.PATH) as f:
        fresh = [f[k + "_index"] for k in STAGES]
    groups = {}
    for j, (n, (num, lock)) in enumerate(
        zip((3086, 3246, 3456), alignment.SOURCES, strict=True)
    ):
        path = earlier.ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert model.sha(path) == lock
        with np.load(path) as f:
            state, steps = f["state"], f["steps"]
            count, error = frozen.old.panel.prefix.audit(state, steps, f["flips"])
            assert count > 0 and error < 1e-10
        start = steps[:, 5] + 2
        follow = steps[:, 6]
        eligible = follow > start

        def at(time, state=state):
            return np.take_along_axis(state, time[:, None, None, None], axis=2)[
                :, :, 0, :
            ][..., [1, 2, 0]]

        base = at(steps[:, 5])
        for stage, clock in zip(STAGES, (start, follow), strict=True):
            key = f"{n}_{stage}"
            use = np.ones(256, bool) if stage == "initial" else eligible
            if j < 2:
                if stage == "initial":
                    ix = index[j]
                else:
                    grid = np.full((2, 256, 9), -1)
                    r, t, h, p = pos
                    take = r == j
                    grid[t[take], h[take], p[take]] = idx[take]
                    assert (grid[:, ~use] == -1).all()
                    ix = grid[:, use]
            else:
                ix = fresh[STAGES.index(stage)]
            assert ix.shape == (2, int(use.sum()), 9) and ix.min() >= 0
            unique, previous = records[("prior_" if j < 2 else "new_") + stage]
            fixed = unique[ix]
            np.testing.assert_allclose(
                fixed[..., 4:7],
                np.broadcast_to(base[use], fixed[..., 4:7].shape),
                atol=1e-12,
                rtol=0,
            )
            revised = fixed.copy()
            revised[..., 4:7] = at(clock)[use]
            np.testing.assert_array_equal(revised[..., :4], fixed[..., :4])
            np.testing.assert_array_equal(revised[..., 7:], fixed[..., 7:])
            assert np.isfinite(revised).all() and np.any(revised != fixed)
            groups[key] = (
                {"fixed": fixed.reshape(-1, 16), "updated": revised.reshape(-1, 16)},
                previous[:, :, ix.ravel()],
                use,
            )
    return groups


def run(path, dest):
    groups = build()
    assert not dest.exists() and not dest.with_suffix(".json").exists()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    with np.load(fit.base.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
        h = f["h"][3] / f["scale"]
    doc = {
        "seeds": np.array(frozen.SEEDS),
        "weights": np.array([model.sha(p) for p in frozen.weights()]),
    }
    times = {}
    for key, (inputs, reference, use) in groups.items():
        print(key, int(use.sum()), flush=True)
        doc[key + "_use"] = use
        outputs = {k: [] for k in ARMS}
        times[key] = {k: [] for k in ARMS}
        for i, p in enumerate(frozen.weights()):
            with np.load(p) as f:
                weights = {"w_" + k: f["w_" + k] for k in fit.base.FIT}
            for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                rows = inputs[arm]
                raw = weights.copy()
                clock = {"read": {}}
                fit.base.predict(
                    reader, raw, torch.from_numpy(rows.reshape(-1, 2, 8)), clock
                )
                assert raw["audit"].max() < 1e-8 and not raw["relationOff"].any()
                check = {
                    **weights,
                    **{"verify_" + k: raw[k] for k in frozen.METHODS[:6]},
                }
                earlier.cause.checks.validate_readers(check, "verify", rows, h)
                scores = np.stack([raw[k] for k in frozen.METHODS[:6]])
                if arm == "fixed":
                    np.testing.assert_allclose(scores, reference[i], rtol=0, atol=1e-9)
                outputs[arm].append(scores)
                times[key][arm].append(clock["read"])
        for arm in ARMS:
            doc[key + "_" + arm] = np.stack(outputs[arm])
    assert torch.equal(before, reader.base.net.ordinary())
    doc["ordinary"] = np.array([6, 0])
    model.save(dest, doc)
    with dest.with_suffix(".json").open("x") as f:
        print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else PATH)
