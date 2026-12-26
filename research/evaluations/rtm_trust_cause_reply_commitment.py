"""R1724. Bind conditional forecasts and all score inputs before requesting targets."""

import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_trust_cause_reply_adjust_score as grade
import rtm_trust_cause_reply_frozen as run
import torch

panel, hist = run.panel, run.fit.hist
sha, root = run.seal.sha, panel.root
SEAL = root / "rtm-autoresearch-1724-commitment.json"


def paths():
    folder = Path(__file__).resolve().parent
    return [
        panel.OBS,
        panel.PATH,
        run.PATH,
        run.fit.PATH,
        run.earlier.PATH,
        *[
            folder / ("rtm_" + m + ".py")
            for m in (
                "trust_cause_reply_adjust",
                "trust_cause_reply_adjust_checks",
                "trust_cause_reply_adjust_score",
                "trust_cause_reply_bound",
                "trust_cause_reply_bound_checks",
                "trust_cause_reply_checks",
                "trust_cause_reply_commitment",
                "trust_cause_reply_discount",
                "trust_cause_reply_discount_checks",
                "trust_cause_reply_discount_score",
                "trust_cause_reply_evidence",
                "trust_cause_reply_evidence_checks",
                "trust_cause_reply_evidence_score",
                "trust_cause_reply_fit",
                "trust_cause_reply_fractions",
                "trust_cause_reply_fresh",
                "trust_cause_reply_frozen",
                "trust_cause_reply_full",
                "trust_cause_reply_full_checks",
                "trust_cause_reply_full_score",
                "trust_cause_reply_history",
                "trust_cause_reply_inputs",
                "trust_cause_reply_noise",
                "trust_cause_reply_noise_checks",
                "trust_cause_reply_noise_score",
                "trust_cause_reply_paired_checks",
                "trust_cause_reply_paired_reader",
                "trust_cause_reply_paired_score",
                "trust_cause_reply_pairs",
                "trust_cause_reply_panel",
                "trust_cause_reply_rank",
                "trust_cause_reply_rank_checks",
                "trust_cause_reply_score",
                "trust_cause_reply_training",
                "trust_cause_reply_trial",
                "trust_cause_reply_trial_checks",
                "trust_cause_conditional_fit",
                "trust_cause_attention_fit",
                "trust_cause_attention_score",
                "trust_cause_states_fit",
                "trust_cause_factors",
                "trust_cause_transfer",
                "trust_cause_transfer_score",
                "timing_seal",
                "timing_trial",
                "trust_shift_attention",
                "age_filter",
                "age_forecast",
                "age_panel",
                "age_panel_score",
                "age_audit_signed",
                "age_fresh",
                "timing_panel_score",
                "pair_replication",
                "product_revision_prospective",
                "trust_cause_attention",
                "trust_cause_interaction",
            )
        ],
    ]


def target(v):
    return root / f"rtm-autoresearch-{v}-reply-outcomes.json.gz"


def forecast(n, seen, q, z, offset, legacy):
    p = z[..., 1].sum(-1)
    valid = (np.arange(8)[:, None] <= n) & seen
    policy = {}
    for k, r in hist.posterior(n).items():
        w = hist.recover(q[:, None], r, valid)
        policy[k] = p[:2, None] + w * (p[2] - p[:2, None])
    w = hist.recover(q[:, None], hist.posterior(n)["updated"], valid)
    for k, s in zip(run.fit.ARMS, offset, strict=True):
        a = w * np.exp(s[:, None])
        policy[k] = p[:2, None] + a / (1 - w + a) * (p[2] - p[:2, None])
    for k in ("no_episode", "no_relation"):
        np.testing.assert_allclose(policy[k], policy["updated"], atol=1e-10, rtol=0)
    fixed = {k: v for k, v in zip(run.LEGACY, legacy, strict=True)}
    for r in hist.noise.RATES:
        w = hist.noise.discount(q, np.broadcast_to(seen, q.shape), r)
        fixed[grade.prev.name(r)] = p[:2] + w * (p[2] - p[:2])
    for v in (*policy.values(), *fixed.values()):
        assert np.isfinite(v).all() and v.min() >= -1e-12 and v.max() <= 1 + 1e-12
    return fixed, policy


def commitment(doc, n, fixed, policy):
    def digest(x):
        return hashlib.sha256(
            np.ascontiguousarray(x, dtype="<f8").tobytes()
        ).hexdigest()

    files = {p.name: sha(p) for p in paths()}
    assert (
        files[run.fit.PATH.name] == run.WEIGHTS
        and files[run.earlier.PATH.name] == run.OLD
    )
    return {
        "run": 1724,
        "archive": panel.digest(doc),
        "attempts": doc["ids"],
        "prior": doc["prior"],
        "files": files,
        "corrected": digest(n),
        "fixed": {k: digest(v) for k, v in fixed.items()},
        "conditional": {k: digest(v) for k, v in policy.items()},
        "rates": list(grade.RATES),
        "mixture": list(hist.REGIMES),
        "primary": "internal",
    }


def load(create=False):
    doc = panel.b.fresh.read(panel.OBS)
    items = doc["entries"]
    assert tuple(e["version"] for e in items) == panel.VERSIONS
    ids = [a for e in items for a in panel.panel.attempts(e)]
    assert (
        len(set(ids)) == len(ids) == 16384 and panel.digest(sorted(ids)) == doc["ids"]
    )
    pair_lock = sha(panel.PATH)
    n, seen, q, z = hist.inputs(panel.PATH, pair_lock)
    with np.load(run.PATH, allow_pickle=False) as f:
        assert str(f["pairs"]) == pair_lock and str(f["archive"]) == panel.digest(doc)
        assert str(f["weights"]) == run.WEIGHTS and str(f["old"]) == run.OLD
        assert tuple(f["names"]) == run.fit.ARMS and tuple(f["legacy"]) == run.LEGACY
        assert max(json.loads(str(f["checks"])).values()) <= 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        fixed, policy = forecast(n, seen, q, z, f["offset"], f["previous"])
    record = commitment(doc, n, fixed, policy)
    key = panel.digest(record)
    if create:
        assert not any(target(v).exists() for v in panel.VERSIONS)
        with SEAL.open("x") as f:
            json.dump(record, f, indent=2, sort_keys=True)
            f.write("\n")
    assert json.loads(SEAL.read_bytes()) == record
    return (
        items,
        key,
        n.reshape(8, 32, 64),
        {k: v.reshape(2, 8, 32, 64) for k, v in fixed.items()},
        {k: v.reshape(2, 8, 8, 32, 64) for k, v in policy.items()},
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(create=not SEAL.exists())[1])
