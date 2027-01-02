"""Fit on four string functions and seal all interventions before scoring."""

import hashlib
import json
import sys
from dataclasses import replace
from functools import partial

import alias_bayes as direct
import alias_memory as neural
import alias_policy as policy
import numpy as np
import torch
from alias_lab import SEEDS, make
from alias_replica import replica


def train(seed):
    env = make(seed, 4, train=True)
    data = (env.old, env.recent, env.truth())
    single = direct.fit(*data)
    pair = direct.fit_mixture(*data)
    models = {}
    trace = {}
    for name, mode in (("inside", "inside"), ("no_read", "off"), ("after", "late")):
        models[name], loss = neural.fit(seed + 1, *data, mode)
        trace[name] = {"loss": loss, "weights": models[name].dump()}
    reader = models["inside"]
    predictors = {
        "single": partial(direct.posterior, rate=single[0], swap=single[1]),
        "mixture": partial(direct.posterior_mixture, params=pair),
        "target_prior": partial(
            direct.posterior_mixture, params=[[0.5, 0.04, 0.5], [0.5, 0.44, 0.5]]
        ),
        "inside": partial(reader.predict, mode="inside"),
        "off": partial(reader.predict, mode="off"),
        "reverse": partial(reader.predict, mode="reverse"),
        "late": partial(reader.predict, mode="late"),
        "after": partial(models["after"].predict, mode="late"),
        "no_read": partial(models["no_read"].predict, mode="off"),
        "external": partial(replica, weights=reader.dump()),
        "recent_only": lambda old, new: reader.predict(
            np.ones_like(old), new, "inside"
        ),
    }
    return predictors, {"single": single, "mixture": pair.tolist(), "training": trace}


def deploy(env, p, a):
    y = env.call(a)
    posterior = policy.update(p, env.codes, a, y)
    chosen = policy.choose(posterior, env.target)
    out, wanted = env.deliver(chosen)
    return {
        "action": a.tolist(),
        "answer": y.tolist(),
        "pair": chosen.tolist(),
        "actual": out.tolist(),
        "wanted": wanted.tolist(),
    }


def decide(env, p):
    return policy.plan(p, env.target, env.codes, env.fee)


def twin(env):
    exchange = np.arange(env.n)[None, :].repeat(len(env.kind), axis=0)
    for i, order in enumerate(env.roles):
        lo, fold = order.argsort()[[0, 4]]
        exchange[i, [lo, fold]] = [fold, lo]
        for x in (env.old[i], env.recent[i]):
            assert np.array_equal(x[:, :, lo], x[:, :, fold])
    return replace(
        env,
        original=np.take_along_axis(exchange, env.original, axis=1),
        current=np.take_along_axis(exchange, env.current, axis=1),
    )


def rename(env, p, infer):
    n = env.n
    # New row i was a[i]. New role j was c[j]. Invert the relation for targets.
    a = np.arange(n)[::-1]
    c = np.roll(np.arange(n), 1)
    orders = direct.permutations(n)
    ids = {tuple(row): i for i, row in enumerate(orders)}
    mapped = np.argsort(c)[orders[:, a]]
    column = [ids[tuple(row)] for row in mapped]
    u = infer(
        env.old[:, ::-1, a, :][:, :, :, c].copy(),
        env.recent[:, ::-1, a, :][:, :, :, c].copy(),
    )
    new_tasks = np.argsort(c)[env.target]
    new_codes = env.codes[:, c]
    old = policy.assess(p, env.target, env.codes)
    new = policy.assess(u, new_tasks, new_codes)
    err = float(abs(u[:, column] - p).max())
    diff = float(abs(new - np.column_stack((old[:, 0], old[:, 1:][:, a]))).max())
    exact = policy.assess(p, env.target, env.codes, exact=True)
    moved = policy.assess(u, new_tasks, new_codes, exact=True)
    optimal = float(
        abs(moved - np.column_stack((exact[:, 0], exact[:, 1:][:, a]))).max()
    )
    assert err < 1e-11, err
    assert optimal < 1e-11, optimal
    assert diff <= policy.TOL + 1e-12, diff
    old[:, 1:] -= env.fee[:, None]
    distinct = np.sort(old, axis=1)[:, -1] - np.sort(old, axis=1)[:, -2] > 1e-9
    first = decide(env, p)
    second = policy.plan(u, new_tasks, new_codes, env.fee)
    mapped_back = np.where(second < 0, -1, a[second])
    assert (first[distinct] == mapped_back[distinct]).all()
    return {
        "posterior_max": err,
        "utility_max": diff,
        "optimal_max": optimal,
        "distinct": int(distinct.sum()),
        "probe_changed": int((first != mapped_back).sum()),
    }


def digest(p):
    return hashlib.sha256(np.ascontiguousarray(p, dtype="<f8").tobytes()).hexdigest()


def revise(env, infer, p, run):
    revised = env.edited()
    # Replay only the audit ID. No future output or current permutation enters inference.
    log = env.old.copy()

    def apply(row):
        log[:, 0, 0] = row
        q = infer(log, env.recent)
        return q, deploy(env, q, decide(env, q))

    changed, attempt = apply(revised[:, 0, 0])
    undone, restored = apply(env.old[:, 0, 0])
    repeated, again = apply(revised[:, 0, 0])
    assert np.array_equal(p, undone) and run == restored
    assert np.array_equal(changed, repeated) and attempt == again
    log[1:] = env.old[1:]
    untouched = infer(log, env.recent)
    assert np.array_equal(untouched[1:], p[1:])
    return {
        "changed": attempt,
        "new": changed.tolist(),
        "restore_digest": digest(undone),
        "reapply_digest": digest(repeated),
        "untouched_digest": digest(untouched[1:]),
    }


def evaluate(seed, n, predictors):
    env = make(seed + n, n)
    posterior = {name: f(env.old, env.recent) for name, f in predictors.items()}
    actions = {k: decide(env, p) for k, p in posterior.items()}
    comparison = float(np.abs(posterior["inside"] - posterior["external"]).max())
    assert comparison < 1e-11
    modes = {}
    opposite = twin(env) if n == 5 else None
    for name, infer in predictors.items():
        p = posterior[name]
        a = actions[name]
        own = deploy(env, p, a)
        result = {
            "prob": p.tolist(),
            "own": own,
            "rename": rename(env, p, infer),
            "never": deploy(env, p, np.full(len(a), -1, dtype=int)),
            "fixed": deploy(env, p, np.zeros_like(a)),
            "mixture": deploy(env, p, actions["mixture"]),
            "inside": deploy(env, p, actions["inside"]),
        }
        if name in (
            "inside",
            "single",
            "mixture",
            "no_read",
            "after",
            "off",
            "external",
        ):
            result["audit"] = revise(env, infer, p, own)
        if opposite is not None:
            result["twin"] = deploy(opposite, p, a)
        modes[name] = result
    return {
        "lab": {k: v.tolist() for k, v in vars(env).items() if k != "n"},
        "external_max": comparison,
        "models": modes,
    }


def main(tag):
    seed = SEEDS[tag]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, report = train(seed)
    record = {
        "seed": seed,
        "training": report,
        "runs": {str(n): evaluate(seed, n, models) for n in (4, 5)},
    }
    print(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1])
