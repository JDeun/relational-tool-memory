"""R1674. Paired comparison of joint-only writes against R1670 and all controls."""

import json
import sys

import numpy as np
import rtm_trust_cause_attention_bound as bound
import rtm_trust_cause_attention_score as prior
import rtm_trust_cause_interaction_fit as fit
import torch

SEALED = "46d1a4d5df5555610b4d2df1fe01baf277304e2712995cb6e5faee8f0f814408"


def report(lock):
    source, p = prior.read(fit, lock)
    baseline, q = prior.read(prior.fit, bound.LOCK)
    path = prior.root / "rtm-autoresearch-1670-attention.json"
    assert prior.seal.sha(path) == SEALED
    ref = json.loads(path.read_bytes())
    assert ref["source"] == bound.LOCK and ref["archive"] == baseline == source
    panels = {}
    for name, key, sl, args in prior.reference():
        assert key == source
        items, y, phase, controls, counts = args
        valid = np.array([e["matched"] for e in items], bool)
        new = dict(zip(fit.ARMS, p[:, sl], strict=True))
        old = dict(zip(prior.fit.ARMS, q[:, sl], strict=True))
        np.testing.assert_allclose(
            new["no_episode"], new["no_relation"], atol=1e-10, rtol=0
        )
        all_prior = controls | {"prior_" + k: v for k, v in old.items()}
        panel = prior.evaluate(items, y, phase, all_prior, counts, new, expected=96)
        original = ref["panels"][name]["brier"]
        assert len(original) == len(all_prior) == 88
        for k, v in original.items():
            assert abs(panel["brier"][("prior_" if k in old else "") + k] - v) < 1e-12
        gain = ((old["internal"] - y) ** 2 - (new["internal"] - y) ** 2)[valid].reshape(
            4, 2, 8, 64
        )
        ph = phase[valid].reshape(gain.shape)
        panel["vsPriorByPhase"] = {
            k: prior.score.compare(gain, ph == i, counts)
            for i, k in enumerate(prior.score.NAMES)
        }
        panels[name] = panel
    return {
        "run": 1674,
        "archive": source,
        "source": lock,
        "primary": "internal",
        "previous": bound.LOCK,
        "newTargets": 0,
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    prior.fit.net.b.decoder.print_report(report(sys.argv[1]))
