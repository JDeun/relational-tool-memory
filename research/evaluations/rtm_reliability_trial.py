"""Paired reliable and error-prone confirmations without feedback from held targets."""

from functools import partial

import rtm_confirmation_reliability as learn
import rtm_confirmation_trial as checks
import rtm_product_revision_prospective as trial

b = learn.b
MODELS = {
    "hard": learn.noise.causes.Filter,
    "gain": learn.FIXED,
    "adaptive": learn.Adaptive,
    "five": partial(learn.noise.NoisyFilter, error=0.05),
}
ARMS = tuple(prefix + k for prefix in ("", "clean_") for k in MODELS)


def schedule(inputs):
    _, _, scores = checks.causes.replay(inputs)
    used = []
    eligible = [i for i, row in enumerate(inputs[2]) if row[3] is not None]
    assert len(eligible) == 32
    for j, (step, gain) in enumerate(zip(eligible, scores, strict=True)):
        n, k = 32 - j, 8 - len(used)
        if k == n or (k > 0 and gain >= checks.costs()[n, k]):
            used.append(step)
    assert len(used) == 8
    return used


def derive(weights, scopes, calls=None):
    cases = []
    groups = ((s, g) for s in trial.SPLITS for g in range(8))
    for (split, group), scope in zip(groups, scopes, strict=True):
        meta = scope["meta"]
        assert (scope["split"], scope["group"]) == (split, group)
        assert meta == b.one.active.manifest(weights, split, group)
        source, inputs, _ = checks.causes.primary(weights, scope, calls[meta["source"]] if calls else None)
        assert set(source.visible) == {i for i, row in enumerate(scope["rows"]) if "current" in row["query"]}
        used = schedule(inputs)
        paths = {}
        for channel in ("confirm", "degraded"):
            paths[channel] = {i: checks.read(source, i, channel) for i in used}
            assert set(used) == {i for i, row in enumerate(scope["rows"]) if channel in row}
        predictions = {}
        for prefix, channel in (("", "degraded"), ("clean_", "confirm")):
            for name, model in MODELS.items():
                result = learn.restore.replay_fixed(inputs, paths[channel], model)
                predictions[prefix + name] = learn.restore.forecast(result)
                if name == "gain" and not prefix:
                    memories = result[:, :16].tolist()
        for i, (_, route, target, _) in enumerate(source.surveys):
            cases.append(
                {
                    "attempt": source.requests[i][1],
                    "ctx": 2 * route + target % 2,
                    "novel": trial.experiment.PANELS[group].startswith("novel/"),
                    "memory": memories[i],
                    "inspected": i in source.visible,
                    "selected": i in used,
                    "altered": paths["confirm"].get(i) != paths["degraded"].get(i),
                    "direct": {key: float(values[i]) for key, values in predictions.items()},
                }
            )
    assert len(cases) == 1024
    return cases


def compare(data, losses, novel, runs):
    cases = data["cases"]
    assert sum(c["selected"] for c in cases) == 256 and sum(c["inspected"] for c in cases) == 1024
    scores = {
        prefix + k: b.pooled(losses[prefix + k] - losses[prefix + "gain"], novel)
        for prefix in ("", "clean_")
        for k in ("hard", "five", "adaptive")
    }
    primary = scores["hard"]
    clean = scores["clean_hard"]
    decision = primary["pass"] and min(primary["perRun"]) >= 0 and min(clean["perRun"]) >= -0.0005
    return {
        "policy": scores,
        "policyPass": decision,
        "firstInspections": 1024,
        "confirmationsPerPath": 256,
        "alteredByRun": {
            str(run): sum(c["altered"] for c in cases[1024 * i : 1024 * (i + 1)]) for i, run in enumerate(runs)
        },
    }
