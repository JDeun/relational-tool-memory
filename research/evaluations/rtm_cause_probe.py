"""R782. Active profile choice with separate target and cause-resolution utilities."""

import argparse
from pathlib import Path

import numpy as np
import rtm_profile_trial as profile
import torch

from rtm_model.revision_evidence import digest

trial, b, ret = profile.trial, profile.b, profile.ret
ROOT = Path("research/results")
ARMS = (*profile.ARMS, "cause")


def read():
    arc = b.fresh.read(ROOT / "rtm-autoresearch-780-profile-evidence.json.gz")
    assert digest(arc["sealed"]) == arc["seal"]
    return arc


def complete(arc):
    extra = {}
    for run in profile.RUNS:
        trial.select_fixture(run)
        with trial.witnesses() as calls:
            for s in arc["sealed"]["data"]["groups"][str(run)]:
                source = b.Inspections(s, calls[s["meta"]["source"]])
                for i, row in enumerate(s["rows"]):
                    if "checks" not in row:
                        continue
                    source[i]
                    for p in range(4):
                        if p != row["target"] and str(p) not in row["checks"]:
                            profile.ask(source, i, p)
                            key = row["query"]["attempt"]
                            extra.setdefault(key, {})[str(p)] = row["checks"][str(p)]
    assert sum(len(v) for v in extra.values()) == 233
    return {"source": arc["seal"], "receipts": extra}


def gains(table):
    q = table.sum(1)
    target = table[:, 1::2].sum()
    reply = 0.01 + 0.98 * ((torch.arange(16)[:, None] >> torch.arange(1, 4)) & 1).double()
    u = table @ reply
    p = u.sum(0)
    z = p * (1 - p)
    direct = (table[:, 1::2].sum(0) @ reply[1::2] - target * p).square() / z
    cause = (u - q[:, None] * p).square().sum(0) / z
    return direct, cause


def path(first, prior, rows, slots, surveys, keys, policy, ask, weight=0.1):
    model = profile.noise.causes.Filter(torch.lerp(prior, first, 0.5), prior)
    predictions = []
    actions = {}
    for i, (obs, base, point, _) in enumerate(rows):
        if i in slots:
            stable = (model.fixed + model.waiting) @ obs
            changed = model.active[0].sum((0, 1)) @ obs
        mass = model.observe(obs, base)
        selected = point
        reply = None
        if i in slots:
            table = torch.stack([stable, changed, model.fault])
            table /= table.sum()
            assert (table.sum(0) - mass).abs().max() < 1e-10
            value, cause = gains(table)
            same = [profile.noise.value(mass, k, 0.01) for k in range(1, 4)]
            np.testing.assert_allclose(value.numpy(), same, atol=1e-10, rtol=0)
            if policy in ("value", "cause"):
                utility = same if policy == "value" else (value + weight * cause).tolist()
                selected = max(range(1, 4), key=lambda p: (utility[p - 1], p == point, -p))
            elif policy == "hash":
                selected = int(digest([keys[i], "profile"]), 16) % 3 + 1
            else:
                assert policy == "same"
            p = [n for n in range(4) if n != surveys[i][2]][selected - 1]
            actions[i] = p
            reply = ask(i, p)
        predictions.append(float(profile.finish(model, obs, selected, reply)[1::2].sum()))
    assert len(actions) == 8
    return np.asarray(predictions), actions


def panels(arc, extra):
    assert arc["seal"] == extra["source"]
    seen = set()
    data = arc["sealed"]["data"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    assert weights.digest == arc["sealed"]["weights"]
    for run in profile.RUNS:
        trial.select_fixture(run)
        groups = data["groups"][str(run)]
        priors = {(s["split"], s["group"]): ret.histories(weights, s, None) for s in groups}
        for j, s in enumerate(groups):
            split, g = s["split"], s["group"]
            swap = int(digest([run, g, "swap"]), 16) % 2 == j // 8
            first = priors[split, (g + 3) % 8][1] if swap else priors[split, g][0]
            source, inputs, _ = ret.rel.checks.causes.primary(weights, s, blind=True)
            slots = set(ret.rel.schedule(inputs))
            keys = [source.requests[i][1] for i in range(64)]
            replies = {}
            for i in slots:
                row = s["rows"][i]
                if keys[i] in extra["receipts"]:
                    seen.add(keys[i])
                    more = extra["receipts"][keys[i]]
                    assert not set(row["checks"]).intersection(more)
                    row["checks"] = row["checks"] | more
                assert set(row["checks"]) == {str(p) for p in range(4) if p != row["target"]}
                for p in row["checks"]:
                    replies[i, int(p)] = profile.ask(source, i, int(p))
            start = 1024 * profile.RUNS.index(run) + 64 * j
            ref = data["cases"][start : start + 64]
            assert [c["attempt"] for c in ref] == keys
            meta = s["meta"]
            packets = arc["outcomes"][meta["name"]]
            labels = np.asarray(
                [
                    trial.verified_outcome(meta, row, packet, arc["seal"], split)
                    for row, packet in zip(s["rows"], packets, strict=True)
                ]
            )
            yield (first, weights.prior, inputs[2], slots, source.surveys, keys), replies, ref, labels
    assert seen == set(extra["receipts"]) and sum(len(v) for v in extra["receipts"].values()) == 233


def audit(arc, extra):
    losses = {k: [] for k in ARMS}
    counts = []
    for args, replies, ref, labels in panels(arc, extra):
        actions = {}
        for k in ARMS:
            used = []

            def lookup(i, p, used=used, replies=replies):
                used.append(i)
                return replies[i, p]

            pred, actions[k] = path(*args, k, lookup)
            assert len(used) == len(set(used)) == 8
            if k in profile.ARMS:
                np.testing.assert_allclose(pred, [r["direct"][k] for r in ref], atol=1e-10, rtol=0)
                assert actions[k] == {i: r["choices"][k] for i, r in enumerate(ref) if r["choices"]}
            losses[k].extend((pred - labels) ** 2)
        counts.append(sum(v != actions["value"][i] for i, v in actions["cause"].items()))
    novel = np.asarray([c["novel"] for c in arc["sealed"]["data"]["cases"]])
    delta = np.asarray(losses["value"]) - losses["cause"]
    variable = b.one.comparison(delta[:1024], novel[:1024])
    stable = b.one.comparison(delta[1024:], novel[1024:])
    controls = {k: b.pooled(np.asarray(losses[k]) - losses["cause"], novel) for k in ("hash", "same")}
    passed = (
        variable["gain"] >= 0.002
        and variable["interval"][0] > 0
        and stable["gain"] >= -0.0005
        and all(v["gain"] >= 0.002 and v["interval"][0] > 0 and v["novel"] >= 0 for v in controls.values())
    )
    return {
        "run": 782,
        "newTargets": 0,
        "extraChecks": 233,
        "checksPerPolicy": 256,
        "source": arc["seal"],
        "extra": digest(extra),
        "different": [sum(counts[:16]), sum(counts[16:])],
        "brier": {k: float(np.mean(v)) for k, v in losses.items()},
        "variableVsValue": variable,
        "stableVsValue": stable,
        "controls": controls,
        "advance": passed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["collect", "audit"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    arc = read()
    if args.mode == "collect":
        b.fresh.write(args.path, complete(arc))
    else:
        b.decoder.print_report(audit(arc, b.fresh.read(args.path)))


if __name__ == "__main__":
    main()
