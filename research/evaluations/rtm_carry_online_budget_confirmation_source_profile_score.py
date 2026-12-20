"""R5680. Distinguish invariance to repeated content from calibrated use of conflict."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_profile as study
import rtm_carry_online_budget_confirmation_source_profile_cost as cost
import rtm_carry_online_budget_confirmation_source_profile_live as live

old, check, source = study.old, study.check, study.source
REG = study.REG
LOCK = "1e7d1a5a087a614f80f41efba929f5118f33c59a3bfbc9c7b11441ca054bdacd"
RUNS = (
    "e7c2130c5a9c052d7fc7d7961c1fe7979d0071fe8166b3a5a0eab9c446ba3a63",
    "f0640784f84aa4d7337ca3015923cc8d787431b0cce60e64dbb95db8534445ce",
)
DEST = check.ROOT / "rtm-autoresearch-5680-confirmation-source-profile_score.json"
RAW = DEST.with_suffix(".npz")
ARMS = (*live.ARMS, "vote", "oracle")
CONTROLS = (
    "vote",
    "direct",
    "individual",
    "removed",
    "preMLP",
    "coefficients",
    "original",
)


def verify(name, doc, v, weights, channels):
    i = old.NAMES.index(name)
    for k, expected in {
        "backbone": name,
        "params": live.PARAMS[name],
        "source": live.LOCK,
        "registration": REG,
        "seeds": live.fusion.SEEDS,
        "run": live.RUN[name],
        "modes": live.MODES,
        "panels": live.PANELS,
        "arms": live.ARMS,
    }.items():
        np.testing.assert_array_equal(doc[k], expected)
        np.testing.assert_array_equal(v[k], expected)
    log = doc["live"]
    if (
        log["revision"] != old.REVISIONS[i]
        or log["backbone"] != name
        or log["ordinary"] != [6, 0]
        or log["calibration"] != 550901
        or log["threads"] != 4
    ):
        raise ValueError("Reader mismatch")
    for key in ("cache", "full", "off"):
        for suffix, tol in (("Normalized", 1e-7), ("Raw", 1e-8)):
            if not all(0 <= x < tol for x in log[key + suffix].values()):
                raise ValueError("Block mismatch")
    if (
        not 0 <= log["legacy"] < 1e-8
        or len(log["gradient"]) != 4
        or not all(
            0 <= x["relative"] < 1e-5 and min(x["norm"]) > 0
            for x in log["gradient"].values()
        )
    ):
        raise ValueError("Gradient mismatch")
    p = []
    errors = []
    for s in range(3):
        prefix = f"s{s}_"
        z = v[prefix + "writes"]
        h = v[prefix + "features"]
        pred = v[prefix + "probabilities"]
        a, b = weights[prefix + "center"]
        sa, sb = weights[prefix + "scale"]
        params = weights[prefix + "params"]
        e = (channels[s, ..., :32] - a) / sa
        r = (channels[s, ..., 32:64] - b) / sb
        np.testing.assert_array_equal(pred[..., 9, :], channels[s, ..., -1])
        np.testing.assert_allclose(
            pred[0, 0, :2, :9],
            weights[prefix + "probabilities"][[0, 2]],
            rtol=0,
            atol=1e-8,
        )
        for m, arm in enumerate(live.fusion.ARMS):
            row = params[m if m < 5 else 0]
            y = e if arm == "individual" else r
            u = 0.15 * np.tanh(e @ row[:256].reshape(32, 8))
            w = 0.15 * np.tanh(y @ row[256:512].reshape(32, 8))
            if arm == "removed":
                w.fill(0)
            if arm in ("swap", "sham"):
                w = np.take(w, getattr(old.ledger, arm.upper()), axis=-2)
            val = np.stack([u, w], axis=-1)
            if m < 5:
                np.testing.assert_allclose(z[..., m, :, :, :], val, rtol=0, atol=1e-10)
            features = h[..., m, :, :]
            if arm in ("removed", "additive"):
                np.testing.assert_allclose(features, 0, rtol=0, atol=1e-8)
            if arm == "direct":
                np.testing.assert_allclose(
                    features,
                    np.concatenate((u * w / 0.01, (u + w) / (0.1 * np.sqrt(2))), -1),
                    rtol=0,
                    atol=1e-10,
                )
            design = np.concatenate(
                (val.reshape(*e.shape[:-1], 16) / 0.1, features), -1
            )
            expected = np.exp(-np.logaddexp(0.0, -(design @ row[512:544] + row[-1])))
            errors.append(float(abs(pred[..., m, :] - expected).max()))
        p.append(pred)
    if not np.isfinite(errors).all() or max(errors) > 1e-8:
        raise ArithmeticError("Failed to reproduce final logits")
    return np.stack(p), max(errors)


def summarize(p, y):
    if p.shape != (3, 4, 2, 5, 10, 32) or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Invalid profile panel")
    agree = p[:, :, 0]
    accuracy = ((agree >= 0.5) == y).mean(-1)
    brier = np.square(agree - y).mean(-1)
    diff = abs(agree - agree[:, 0:1, :1]).max((-1, 2))
    stable = (
        (diff[:, 3, 0] <= 1e-8)
        & (accuracy[:, 3, :, 0] == 1).all(1)
        & (brier[:, 3, :, 0] <= 0.005).all(1)
    )
    conflict = p[:, :, 1].swapaxes(2, 3)
    # Reference is only an orientation for enumeration. Both controls are
    # functions of the reported vote counts and the observed C0 value.
    vote, oracle = cost.controls(y)
    controls = np.broadcast_to(np.stack((vote, oracle)), (3, 4, 2, 5, 32))
    joined = np.concatenate((conflict, controls), 2)
    scores = cost.score(joined, y)
    total = scores[..., 3]
    if (total + 1e-12 < total[:, :, [-1]]).any():
        raise ArithmeticError("Cost below Bayes limit")
    grouped = scores.mean(axis=4)
    mean = np.einsum("smakpf,k->smapf", grouped, cost.WEIGHTS)
    avg = mean.mean(-2)
    loss = avg[..., 3]
    hidden = loss[:, 3, 0]
    gain = loss[:, 0, 0] - hidden
    advantage = loss[:, 3, [ARMS.index(k) for k in CONTROLS]] - hidden[:, None]
    unique = (advantage >= 0.0001).all(-1)
    both = gain >= 0.001
    doc = {
        "accuracy": accuracy.tolist(),
        "brier": brier.tolist(),
        "maxShift": diff.tolist(),
        "stable": stable.tolist(),
        "mean": avg.tolist(),
        "byPrice": mean[:, 3].tolist(),
        "gain": gain.tolist(),
        "advantage": advantage.tolist(),
        "improves": both.tolist(),
        "unique": unique.tolist(),
        "byDissent": grouped[:, 3, 0].mean(2).tolist(),
    }
    return doc, scores


def report():
    source.prev.verify(study.DEST, LOCK)
    source.prev.verify(old.DEST, study.LOCK)
    if check.sha(study.RAW) != live.LOCK:
        raise ValueError("Missing profiles")
    with np.load(study.RAW) as v:
        channels = v["channels"]
        cases = v["cases"]
        np.testing.assert_array_equal(cases, study.binding.CASES)
        y = cases[:, 2] ^ cases[:, 3]
        counts = v["counts"][1]
        # Each pair supplies two groups with the same parity. Read directly.
        parity = (counts[..., 0, 1] + counts[..., 1, 0]) / 8.0
        vote = np.where(cases[None, :, 3], 1 - parity, parity)
        np.testing.assert_array_equal(vote, cost.controls(y)[0])
    doc = {
        "run": 5680,
        "source": LOCK,
        "registration": REG,
        "runs": RUNS,
        "names": old.NAMES,
        "arms": ARMS,
        "controls": CONTROLS,
        "modes": live.MODES,
        "seeds": live.fusion.SEEDS,
        "fields": cost.FIELDS,
        "weights": cost.WEIGHTS.tolist(),
        "prices": cost.PRICES,
        "axes": {
            "scores": "seed mode arm dissent case price field",
            "mean": "seed mode arm field",
            "byPrice": "seed arm price field for both",
            "byDissent": "seed dissent field for both/hidden",
            "accuracy": "seed mode agreementLayout arm",
            "brier": "seed mode agreementLayout arm",
            "maxShift": "seed mode arm",
            "gain": "seed (raw minus both)",
            "advantage": "seed control minus hidden for both",
        },
    }
    raw = {"cases": cases}
    for i, name in enumerate(old.NAMES):
        observed = (
            check.ROOT
            / f"rtm-autoresearch-{live.RUN[name]}-confirmation-source-profile_live-{name}.json"
        )
        source.prev.verify(observed, RUNS[i])
        params = (
            check.ROOT
            / f"rtm-autoresearch-{5674 + i}-confirmation-source-fusion-{name}.npz"
        )
        if check.sha(params) != live.PARAMS[name]:
            raise ValueError("Modified adapter")
        with np.load(observed.with_suffix(".npz")) as v, np.load(params) as u:
            p, error = verify(name, json.loads(observed.read_text()), v, u, channels)
        doc[name], raw[name + "_scores"] = summarize(p, y)
        doc[name]["auditMax"] = error
    for k in ("stable", "improves", "unique"):
        doc[k] = all(all(doc[name][k]) for name in old.NAMES)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "source",
            "registration",
            "runs",
            "names",
            "arms",
            "controls",
            "modes",
            "seeds",
            "fields",
            "weights",
            "prices",
        ),
    )
