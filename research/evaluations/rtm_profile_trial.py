"""R780–781. Pick which non-target profile to verify with a fixed number of checks."""

import argparse
from pathlib import Path

import numpy as np
import rtm_retrieval_trial as ret
import torch

from rtm_model.revision_evidence import digest

b, trial = ret.b, ret.trial
noise = ret.rel.learn.noise
RUNS = (780, 781)
ARMS = ("value", "same", "hash")


def finish(model, obs, point, reply):
    if reply is not None:
        assert point in (1, 2, 3) and reply in (0, 1)
        likelihood = 0.01 + 0.98 * (((torch.arange(16) >> point) & 1) == reply).double()
        z = obs.sum(1)
        factor = (obs @ likelihood) / torch.where(z > 0, z, torch.ones_like(z))
        model.fixed *= factor
        model.waiting *= factor
        model.active[0] *= factor
        model.active[1] *= (model.base @ likelihood)[None, :, None]
        model.shared *= likelihood
        model.fault *= likelihood
    return model.finish(point, None, None)[0]


def ask(source, i, profile):
    row = source.scope["rows"][i]
    meta = source.meta
    gate, route, target, _ = source.surveys[i]
    assert i in source.visible and profile in range(4) and profile != target
    channel = "degraded"
    nonce = digest([trial.domain(source.scope["split"]), meta["name"], row["episode"], "recheck", channel, profile])
    if source.call is not None:
        log = row.setdefault("checks", {})
        if str(profile) not in log:
            points = [[profile] if lane == route else [] for lane in range(2)]
            log[str(profile)] = trial.request_packets(
                source.call, meta["name"], meta["plan"], row["episode"], nonce, channel, points, target
            )
    packets = row["checks"][str(profile)]
    g, r, states = trial.verified_pair(packets, meta, source.requests[i][0], nonce, trial.fixture.after, target)
    assert (gate, route) == (g, r) and states[1 - route] == (0, 0) and states[route][0] == 1 << profile
    return states[route][1] >> profile


def play(first, prior, rows, slots, surveys, keys, policy, lookup):
    model = noise.causes.Filter(torch.lerp(prior, first, 0.5), prior)
    forecasts = []
    actions = {}
    for i, (obs, base, point, reported) in enumerate(rows):
        mass = model.observe(obs, base)
        reply = None
        chosen = point
        if i in slots:
            assert reported in (0, 1)
            target = surveys[i][2]
            candidates = [j for j in range(4) if j != target]
            gains = [noise.value(mass, p, 0.01) for p in (1, 2, 3)]
            if policy == "value":
                chosen = max((1, 2, 3), key=lambda p: (gains[p - 1], p == point, -p))
            elif policy == "hash":
                chosen = 1 + int(digest([keys[i], "profile"]), 16) % 3
            else:
                assert policy == "same"
            profile = candidates[chosen - 1]
            actions[i] = profile
            reply = lookup(i, profile)
        posterior = finish(model, obs, chosen, reply)
        forecasts.append(float(posterior[1::2].sum()))
    assert len(actions) == 8 and len(forecasts) == 64
    return forecasts, actions


def derive(weights, groups, collect=False):
    result = []
    for run in RUNS:
        trial.select_fixture(run)
        if collect:
            groups[str(run)] = b.one.collect_scopes(weights, survey_only=True)
        if collect:
            with trial.witnesses() as calls:
                result.extend(block(weights, groups[str(run)], calls))
        else:
            result.extend(block(weights, groups[str(run)], None))
    assert len(result) == 2048 and len({c["attempt"] for c in result}) == 2048
    return result


def block(weights, groups, calls):
    priors = {}
    for j, s in enumerate(groups):
        split, g = s["split"], s["group"]
        assert (split, g) == (trial.SPLITS[j // 8], j % 8)
        assert s["meta"] == b.one.active.manifest(weights, split, g)
        priors[split, g] = ret.histories(weights, s, calls)
    assert len(priors) == 16
    for j, s in enumerate(groups):
        split, g = s["split"], s["group"]
        call = calls[s["meta"]["source"]] if calls else None
        source, inputs, _ = ret.rel.checks.causes.primary(weights, s, call, blind=True)
        assert set(source.visible) == {i for i, row in enumerate(s["rows"]) if "current" in row["query"]}
        slots = set(ret.rel.schedule(inputs))
        swap = int(digest([trial.fixture.run, g, "swap"]), 16) % 2 == j // 8
        first = priors[split, (g + 3) % 8][1] if swap else priors[split, g][0]
        keys = [source.requests[i][1] for i in range(64)]
        predictions = {}
        actions = {}
        for policy in ARMS:
            predictions[policy], actions[policy] = play(
                first,
                weights.prior,
                inputs[2],
                slots,
                source.surveys,
                keys,
                policy,
                lambda i, p, source=source: ask(source, i, p),
            )
        for i, row in enumerate(s["rows"]):
            choices = {k: a[i] for k, a in actions.items() if i in a}
            assert {str(v) for v in choices.values()} == set(row.get("checks", {}))
            if choices:
                assert choices["same"] == source.requests[i][2]
            yield {
                "attempt": keys[i],
                "swapped": swap,
                "inspected": i in source.visible,
                "choices": choices,
                "novel": trial.experiment.PANELS[g].startswith("novel/"),
                "direct": {k: v[i] for k, v in predictions.items()},
            }


def verify(sealed, weights):
    assert sealed["weights"] == weights.digest and sealed["costs"] == [b.COST_HASH, ret.rel.checks.HASH]
    data = sealed["data"]
    cases = derive(weights, data["groups"])
    for row, x in zip(data["cases"], cases, strict=True):
        assert row | {"direct": x["direct"]} == x and set(row["direct"]) == set(ARMS)
        assert all(abs(x["direct"][k] - row["direct"][k]) < 1e-10 for k in ARMS)
    return {k: [r["direct"][k] for r in data["cases"]] for k in ARMS}


def audit(archive, forecasts):
    sealed = archive["sealed"]
    data = sealed["data"]
    cases = data["cases"]
    labels = []
    ids = set()
    assert len(archive["outcomes"]) == 32
    for run in RUNS:
        trial.select_fixture(run)
        for s in data["groups"][str(run)]:
            meta = s["meta"]
            packets = archive["outcomes"][meta["name"]]
            for row, packet in zip(s["rows"], packets, strict=True):
                ids.add(packet["receipt"]["attempt"])
                assert row["query"]["attempt"] == cases[len(labels)]["attempt"]
                labels.append(trial.verified_outcome(meta, row, packet, archive["seal"], s["split"]))
    assert len(ids) == len(labels) == 2048
    actions = [c["choices"] for c in cases if c["choices"]]
    assert len(actions) == 256 and sum(c["inspected"] for c in cases) == 1024
    assert all(set(a) == set(ARMS) for a in actions)
    novel = np.array([c["novel"] for c in cases])
    losses = {k: (np.array(v) - labels) ** 2 for k, v in forecasts.items()}
    contrasts = {k: b.pooled(losses[k] - losses["value"], novel) for k in ARMS[1:]}
    return {
        "runs": list(RUNS),
        "seal": archive["seal"],
        "targets": len(ids),
        "inspections": 1024,
        "uniqueChecks": sum(len(set(a.values())) for a in actions),
        "checksPerPolicy": len(actions),
        "differentFromFirst": {k: sum(a[k] != a["same"] for a in actions) for k in ARMS},
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "comparisons": contrasts,
        "policyPass": all(c["pass"] for c in contrasts.values()),
        "releaseEligible": False,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["seal", "outcomes", "audit"])
    for key in ("data", "output"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--published")
    args = p.parse_args()
    torch.set_num_threads(1)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    if args.mode == "seal":
        groups = {}
        cases = derive(weights, groups, True)
        sealed = {
            "weights": weights.digest,
            "costs": [b.COST_HASH, ret.rel.checks.HASH],
            "source": b.decoder.sha256_file(Path(__file__)),
            "fixture": b.decoder.sha256_file(Path(trial.__file__)),
            "data": {"groups": groups, "cases": cases},
        }
        forecasts = verify(sealed, weights)
        seal = digest(sealed)
        b.fresh.write(args.output, {"sealed": sealed, "seal": seal})
        b.decoder.print_report(
            {
                "runs": list(RUNS),
                "commitment": seal,
                "forecasts": digest(forecasts),
                "cases": len(cases),
                "archive": b.decoder.sha256_file(args.output),
            }
        )
        return
    archive = b.fresh.read(args.data)
    assert digest(archive["sealed"]) == archive["seal"]
    forecasts = verify(archive["sealed"], weights)
    if args.mode == "outcomes":
        assert archive["seal"] == args.published
        outcomes = b.decoder.excursion.outcomes(archive["sealed"], archive["seal"], RUNS)
        b.fresh.write(args.output, archive | {"outcomes": outcomes})
    else:
        b.decoder.print_report(audit(archive, forecasts))


if __name__ == "__main__":
    main()
