"""R1676. Compare paired state supervision on tool and cause outcomes separately."""

import json
import sys

import numpy as np
import rtm_trust_cause_interaction_score as previous
import rtm_trust_cause_states_fit as fit
import torch

prior = previous.prior
seal, score = prior.seal, prior.score
OLD = "6e8f73fa1f338d01b503996895acdbd03ec09363ea3b78a2ab2fd3f0963fd9b5"
SEALED = "fb40edcd29ed86959675bc1e4b2188d7fd17e5d3d9cd731c9154a0625503102f"


def joint_states(module):
    with np.load(module.PATH, allow_pickle=False) as f:
        return f["joint"].sum(-1).reshape(8, 8, 32, 64, 4)


def by_phase(delta, ph, counts):
    assert ph.shape == delta.shape == (4, 2, 8, 64)
    masks = {k: ph == i for i, k in enumerate(score.NAMES)}
    masks["all"] = np.ones_like(ph, bool)
    return {k: score.compare(delta, mask, counts) for k, mask in masks.items()}


def cause_metrics(states, ph, counts):
    assert np.isin(ph, range(5)).all()
    target = np.eye(4)[ph.clip(max=3)]
    loss = {k: ((p - target) ** 2).sum(-1) for k, p in states.items()}
    masks = {k: ph == i for i, k in enumerate(score.NAMES)}
    masks["all"] = np.ones_like(ph, bool)
    return {
        "brier": {
            k: {g: float(v[m].mean()) for g, m in masks.items()}
            for k, v in loss.items()
        },
        "vs": {
            k: by_phase(loss[k] - loss["internal"], ph, counts)
            for k in ("old_internal", "no_relation", "direct", "mixed")
        },
    }


def inspect_panel(args, controls, new, states):
    items, y, phase, _, counts = args
    valid = np.array([e["matched"] for e in items], bool)
    for k in ("no_episode", "no_relation"):
        np.testing.assert_allclose(new[k], controls["age_both"], atol=1e-10, rtol=0)
    p = prior.evaluate(
        items, y, phase, controls, counts, new, expected=len(controls) + 8
    )
    ph = phase[valid].reshape(4, 2, 8, 64)
    diff = (controls["old_internal"] - y) ** 2 - (new["internal"] - y) ** 2
    p["vsPriorByPhase"] = by_phase(diff[valid].reshape(ph.shape), ph, counts)
    p["cause"] = cause_metrics(
        {k: v[valid].reshape(*ph.shape, 4) for k, v in states.items()}, ph, counts
    )
    return p


def report(lock):
    source, p = prior.read(fit, lock)
    baseline, q = prior.read(previous.fit, OLD)
    first, r = prior.read(prior.fit, previous.bound.LOCK)
    path = prior.root / "rtm-autoresearch-1674-interaction.json"
    assert seal.sha(path) == SEALED
    ref = json.loads(path.read_bytes())
    assert ref["source"] == OLD and ref["archive"] == baseline == source == first
    with np.load(fit.PATH, allow_pickle=False) as f:
        for k, v in fit.teacher().items():
            np.testing.assert_array_equal(f[k], v)
    state, old = joint_states(fit), joint_states(previous.fit)
    np.testing.assert_allclose(state[5], state[7], atol=1e-10, rtol=0)
    np.testing.assert_allclose(state[7], old[7], atol=1e-10, rtol=0)
    panels = {}
    for name, key, sl, args in prior.reference():
        assert key == source

        def unpack(arr, labels=fit.ARMS, prefix="", sl=sl):
            return dict(zip([prefix + k for k in labels], arr[:, sl], strict=True))

        controls = (
            args[3] | unpack(r, prior.fit.ARMS, "prior_") | unpack(q, prefix="old_")
        )
        assert len(controls) == 96
        out = inspect_panel(
            args, controls, unpack(p), unpack(state) | unpack(old, prefix="old_")
        )
        original = ref["panels"][name]["brier"]
        assert len(original) == 96
        for k, v in original.items():
            assert abs(out["brier"][("old_" if k in fit.ARMS else "") + k] - v) < 1e-12
        panels[name] = out
    return {
        "run": 1676,
        "source": lock,
        "previous": OLD,
        "archive": source,
        "primary": "internal",
        "newTargets": 0,
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    prior.fit.net.b.decoder.print_report(report(sys.argv[1]))
