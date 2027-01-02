"""R5676. Audit live fusion runs and evaluate the same inspection decisions on new mixtures."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_fusion_audit as audit
import rtm_carry_online_budget_confirmation_source_fusion_gates as gates
import rtm_carry_online_budget_confirmation_source_fusion_input as ledger
import rtm_carry_online_budget_confirmation_source_structured_score as prev
import torch

base, old, source, check = prev.base, prev.old, prev.source, prev.check
REG = "bcc9f3ee91f73252261f9b2eaa89b3f4c5b138b2"
LOCK = "2cc288db61d53e62540548fb112256a0321af04a1c59d1f8f075b807262f2708"
WRITER = "6bbb898c3559a2fdeb1333a69936b42f9a583211ee9b8c11ff848ae5fd298dac"
RUNS = (
    "372a1982020b8a9d10f4225b039d5cf3ea73a71df016bfc0290838c4ed6ecae4",
    "d8cb9fc7a582e0f3f1911ea3016850450b3060d9b0a49ed6b5e28c70a9d0e74b",
)
NAMES = ("qwen", "gemma")
REVISIONS = (
    "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "433813a669639fd7eaa83155828e9000ed357d53",
)
DEST = check.ROOT / "rtm-autoresearch-5676-confirmation-source-fusion_score.json"
RAW = DEST.with_suffix(".npz")


def live_check(doc, index):
    name = NAMES[index]
    for field, value in {
        "run": 5674 + index,
        "registration": REG,
        "backbone": name,
        "source": WRITER,
        "layouts": list(gates.LAYOUTS),
        "arms": list(gates.ARMS),
        "seeds": list(audit.SEEDS),
        "steps": 96,
        "lr": 0.02,
        "gradientClip": 1,
    }.items():
        if doc[field] != value:
            raise ValueError("Unexpected " + field)
    live = doc["live"]
    if (
        live["revision"] != REVISIONS[index]
        or live["backbone"] != name
        or live["calibration"] != 550901
        or live["ordinary"] != [6, 0]
        or live["threads"] != 4
    ):
        raise ValueError("Unexpected backbone or base prompt drift")
    kinds = {"hidden", "preMLP", "coefficients", "write"}
    if not 0 <= live["legacy"] < 1e-8 or set(live["gradient"]) != kinds:
        raise ValueError("Missing gradient or disagreeing reference")
    for k, keys in (
        ("cache", kinds),
        ("full", {"hidden", "preMLP"}),
        ("off", {"experienceOff", "relationOff"}),
    ):
        for suffix, tol in (("Raw", 1e-8), ("Normalized", 1e-7)):
            test = live[k + suffix]
            if set(test) != keys or not all(0 <= v < tol for v in test.values()):
                raise ValueError("Block check failed")
    for row in live["gradient"].values():
        if (
            not 0 <= row["relative"] < 1e-5
            or len(row["norm"]) != 2
            or not all(0 < x < np.inf for x in row["norm"])
        ):
            raise ValueError("Gradient check failed")
    t = np.asarray(doc["seconds"])
    if t.shape != (3, 5, 2) or not ((t > 0) & np.isfinite(t)).all():
        raise ValueError("Missing costs")
    return t.mean(0).tolist()


def paired(p, original, direct):
    if (
        p.shape != (3, 5, 9, 32)
        or original.shape != (3, 5, 32)
        or direct.shape != (32, 2)
    ):
        raise ValueError("Missing static forecasts")
    rule = np.broadcast_to(direct[:, 0], (3, 2, 1, 32))
    table = np.concatenate((p[:, [0, 2]], original[:, [0, 2], None, :], rule), axis=2)
    u = np.stack((table, np.take(table, ledger.SWAP, axis=-1)), axis=-1)
    np.testing.assert_array_equal(u[:, :, -1], np.broadcast_to(direct, (3, 2, 32, 2)))
    np.testing.assert_allclose(u[:, :, 7], u[:, :, 0, :, ::-1], atol=1e-8, rtol=0)
    np.testing.assert_allclose(u[:, :, 8], u[:, :, 0], atol=1e-8, rtol=0)
    return u


def read(index, channels, direct):
    name = NAMES[index]
    path = (
        check.ROOT
        / f"rtm-autoresearch-{5674 + index}-confirmation-source-fusion-{name}.json"
    )
    source.prev.verify(path, RUNS[index])
    doc = json.loads(path.read_text())
    seconds = live_check(doc, index)
    with np.load(path.with_suffix(".npz")) as v:
        for k in ("run", "source", "registration"):
            np.testing.assert_array_equal(v[k], doc[k])
        np.testing.assert_array_equal(v["name"], name)
        checks = [audit.verify(v, i) for i in range(3)]
        for i in range(3):
            for k, x in zip(
                ("experience", "relation", "original"), channels[i], strict=True
            ):
                np.testing.assert_allclose(v[f"s{i}_{k}"], x.numpy(), atol=1e-9, rtol=0)
        p = np.stack([v[f"s{i}_probabilities"] for i in range(3)])
        original = np.stack([v[f"s{i}_original"] for i in range(3)])
    mechanism = gates.mechanism(p, direct[:, 0].astype(np.int64))
    return paired(p, original, direct), {
        "seconds": seconds,
        "audits": checks,
        "mechanism": mechanism,
    }


def evaluate(u, states, child, worlds, net, direct):
    axes = (*u.shape[:3], len(base.PRICES))
    scores = np.empty((*axes, len(base.L), len(worlds), len(base.FIELDS)))
    actions = np.empty((*axes, len(base.L), len(states)), dtype=np.int8)
    # Two bits per current choice (skip/audit/sentinel), four cases per byte.
    queries = np.empty((*axes, len(states), 8), dtype=np.uint8)
    for seed in range(3):
        cache = {}
        for layout, arm in np.ndindex(u.shape[1:3]):
            forecasts = u[seed, layout, arm]
            key = forecasts.tobytes()
            row = (seed, layout, arm)
            if key in cache:
                for target in (actions, queries, scores):
                    target[row] = target[cache[key]]
                continue
            cache[key] = row
            for i, price in enumerate(base.PRICES):
                stop, query, cells = base.current(forecasts, net[seed], direct, price)
                action, _ = base.planner.solve(
                    states, child, net[seed], stop, base.L, price=base.PRICE
                )
                mass = base.paths.flow(states, child, action, worlds)
                scores[(*row, i)] = base.integrate(states, mass, cells, worlds, base.L)
                actions[(*row, i)] = action
                queries[(*row, i)] = pack(query)
        print("finished seed", seed, flush=True)
    return scores, actions, queries


def pack(q):
    if (
        q.ndim != 2
        or q.shape[1] != 32
        or q.dtype.kind not in "iu"
        or not ((0 <= q) & (q <= 2)).all()
    ):
        raise ValueError("Invalid query choice")
    return q.reshape(-1, 8, 4).astype(np.uint8) @ np.array([1, 4, 16, 64], np.uint8)


def summarize(scores):
    if scores.shape != (3, 2, 11, 2, 6, 20, 11) or not np.isfinite(scores).all():
        raise ValueError("Incomplete cost panel")
    np.testing.assert_allclose(scores[..., 2:5].sum(-1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        scores[..., 10], scores[..., 1] + scores[..., 9], rtol=0, atol=1e-12
    )
    opened = scores[..., 7:9].sum(-1)
    np.testing.assert_allclose(
        scores[..., 9], base.PRICE * opened / base.L[:, None], rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(scores[:, 0, -1], scores[:, 1, -1])
    mean = scores.mean((3, 4, 5))
    return dict(mean=mean.tolist(), **gates.compare(mean[..., 10]))


def report():
    torch.set_num_threads(1)
    for path, sha in (
        (prev.DEST, LOCK),
        (old.DEST, prev.LOCK),
        (base.DEST, old.LOCK),
        (base.old.DEST, base.LOCK),
    ):
        source.prev.verify(path, sha)
    cases, _, direct = base.old.old.binding()
    np.testing.assert_array_equal(cases, ledger.CASES)
    writer = base.old.old.WRITER.with_suffix(".npz")
    if check.sha(writer) != WRITER:
        raise ValueError("Missing trained memory")
    with np.load(writer) as data:
        channels = [ledger.inputs(data, i) for i in range(3)]
    with np.load(prev.RAW) as f:
        worlds = f["worlds"][12:]
        baseline = f["scores"][:, :, :, 12:, 0, :]
        old_actions = f["actions"][:, :, 0]
        old_queries = f["queries"][:, :, 0]
    np.testing.assert_array_equal(
        worlds, base.old.old.law.worlds(prev.NEW_M, prev.NEW_TV)
    )
    with np.load(base.old.RAW) as f:
        states = f["states"]
    with np.load(base.RAW) as f:
        child = f["child"]
    with np.load(old.RAW) as f:
        net = f["prediction"]
        np.testing.assert_array_equal(f["seeds"], old.SEEDS)
    doc = {
        "run": 5676,
        "source": LOCK,
        "registration": REG,
        "inputs": RUNS,
        "names": NAMES,
        "seeds": audit.SEEDS,
        "arms": gates.COST_ARMS,
        "layouts": gates.COST_LAYOUTS,
        "prices": base.PRICES,
        "horizons": base.L.tolist(),
        "fields": base.FIELDS,
        "gates": gates.GATES,
        "posteriorSeeds": old.SEEDS,
        "writer": WRITER,
        "axes": {
            "prefix": "qwen_ or gemma_",
            "scores": "seed layout arm price horizon world field",
            "actions": "seed layout arm price horizon state",
            "queries": "seed layout arm price state byte (little-endian two bits per case)",
            "pairs": "seed layout arm case (reported, reversed)",
            "mean": "seed layout arm field",
            "flags": "seed layout gate",
            "seconds": "first five arms, mean training and catalog seconds per seed",
        },
    }
    raw = {"worlds": worlds}
    ref = None
    for i, name in enumerate(NAMES):
        u, diag = read(i, channels, direct)
        scores, actions, queries = evaluate(u, states, child, worlds, net, direct)
        np.testing.assert_allclose(scores[:, 0, 9], baseline, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(actions[:, 0, 9], old_actions)
        np.testing.assert_array_equal(
            queries[:, 0, 9].reshape(-1, 8), pack(old_queries.reshape(-1, 32))
        )
        if ref is not None:
            for x, y in zip((scores, actions, queries), ref, strict=True):
                np.testing.assert_array_equal(x[:, :, -1], y[:, :, -1])
        ref = scores, actions, queries
        doc[name] = {**diag, **summarize(scores)}
        raw.update(
            {
                name + "_" + k: v
                for k, v in {
                    "scores": scores,
                    "actions": actions,
                    "queries": queries,
                    "pairs": u,
                }.items()
            }
        )
    doc["mechanism"] = all(doc[k]["mechanism"]["passed"] for k in NAMES)
    for key in gates.GATES:
        doc[key] = all(doc[k][key] for k in NAMES)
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
            "inputs",
            "names",
            "seeds",
            "arms",
            "layouts",
            "prices",
            "horizons",
            "fields",
            "gates",
            "posteriorSeeds",
            "writer",
        ),
    )
