"""R786. Reversible abstention with matched original and misbound histories."""

import numpy as np
import rtm_action_trust as action
import torch

probe, profile, b = action.probe, action.profile, action.b


def path(first, prior, args, actions, ask):
    filters = [profile.noise.causes.Filter(start, prior) for start in (first, prior, torch.lerp(prior, first, 0.5))]
    w = prior.new_tensor([0.5, 0.5])
    trace = []
    for i, (obs, base, point, _) in enumerate(args[2]):
        reply = None
        if i in actions:
            point = 1 + [p for p in range(4) if p != args[4][i][2]].index(actions[i])
            reply = ask(i, actions[i])
        for m in filters:
            m.observe(obs, base)
        masses = torch.stack([profile.finish(m, obs, point, reply) for m in filters])
        w *= torch.stack([m.normalizer for m in filters[:2]])
        w /= w.sum()
        assert float((masses[2] - w @ masses[:2]).abs().max()) < 1e-10
        trace.append([*masses[:, 1::2].sum(1).tolist(), float(w[0])])
    return np.asarray(trace)


def paired():
    arc = probe.read()
    extra = b.fresh.read(probe.ROOT / "rtm-autoresearch-782-extra.json.gz")
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    records = []
    observed = []
    for j, (args, replies, ref, y) in enumerate(probe.panels(arc, extra)):
        run = profile.RUNS[j // 16]
        groups = arc["sealed"]["data"]["groups"][str(run)]
        g = j % 8
        offset = (j // 8 % 2) * 8
        pair = [probe.ret.histories(weights, groups[offset + k], None)[n] for n, k in enumerate([g, (g + 3) % 8])]
        assert torch.equal(pair[int(ref[0]["swapped"])], args[0])

        def lookup(i, p, replies=replies):
            return replies[i, p]

        reference, actions = action.stream(args, 0, lookup)
        chosen = {i: lookup(i, p) for i, p in actions.items()}

        def replay(i, p, actions=actions, chosen=chosen):
            assert actions[i] == p
            return chosen[i]

        paths = np.stack([path(start, weights.prior, args, actions, replay) for start in pair])
        np.testing.assert_allclose(paths[int(ref[0]["swapped"]), :, 2], reference[1], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(paths[0, :, 1], paths[1, :, 1])
        records.append(paths)
        observed.append(y)
    novel = np.array([c["novel"] for c in arc["sealed"]["data"]["cases"]])
    return np.stack(records), np.stack(observed), novel, arc["seal"]


def study(traces, y, novel):
    old, ignore, continuous, r = np.moveaxis(traces, -1, 0)
    mask = r > 0.5
    held = ~mask
    resumed = mask[:, :, 1:] & held[:, :, :-1]
    conservative = ignore + np.maximum(0, 2 * r - 1) * (old - ignore)
    loss = {
        k: (p - y[:, None, :]) ** 2
        for k, p in {"ignore": ignore, "always": old, "continuous": continuous, "hold": conservative}.items()
    }
    groups = {}
    for j, name in enumerate(("original", "swapped")):
        delta = loss["continuous"][:, j] - loss["hold"][:, j]
        groups[name] = {
            "brier": {k: float(v[:, j].mean()) for k, v in loss.items()},
            "held": int(held[:, j].sum()),
            "resumeTransitions": int(resumed[:, j].sum()),
            "resumedScopes": int(resumed[:, j].any(1).sum()),
            "gain": summarize(delta, novel),
        }
    full = summarize((loss["ignore"] - loss["hold"]).mean(1), novel)
    wrong = groups["swapped"]["gain"]
    passed = (
        wrong["gain"] >= 0.001
        and wrong["interval"][0] > 0
        and groups["original"]["gain"]["gain"] >= -0.0005
        and full["gain"] >= 0.001
        and full["interval"][0] > 0
        and full["novel"] >= 0
    )
    return {"groups": groups, "vsIgnore": full, "advance": passed}


def summarize(delta, novel):
    scores = b.pooled(delta.ravel(), novel)
    scores.pop("pass")
    return scores


if __name__ == "__main__":
    torch.set_num_threads(1)
    traces, y, novel, seal = paired()
    b.decoder.print_report({"run": 786, "newTargets": 0, "source": seal, **study(traces, y, novel)})
