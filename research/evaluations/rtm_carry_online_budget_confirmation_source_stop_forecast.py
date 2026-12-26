"""R5694. Commit all local-tool predictions before any target calls."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_score as fit
import rtm_carry_online_budget_confirmation_source_stop_tool as tool
import torch

source, check, old, trial = fit.source, fit.check, fit.old, fit.trial
REG = "b66b8d847ad2679a2cf91ea6dbebd99f2faa8f18"
LOCK = "2f6e31f208d1716822c808f65d604975894bb374b0c3ba4ac08f3710adefb68c"
DEST = check.ROOT / "rtm-autoresearch-5694-confirmation-source-stop_forecast.json"
RAW = DEST.with_suffix(".npz")
N = tool.EPISODES
ARMS = (*fit.METHODS, "vote", "individual", *(f"fixed{k}" for k in range(9)))
SHAPE = (2, 3, len(ARMS))
VOTE = ARMS.index("vote")
IND = ARMS.index("individual")
OFFSET = np.cumsum([0] + [tool.design(i)[2] for i in range(N)])
PRICE = np.array(tool.PRICES)
MAX = 3 + 4 * max(tool.SIZES)


def load():
    torch.set_num_threads(1)
    source.prev.verify(fit.DEST, LOCK)
    source.prev.verify(old.DEST, fit.LOCK)
    source.prev.verify(fit.base.old.DEST, fit.base.LOCK)
    policies = np.zeros((*SHAPE, len(tool.LENGTH), 9, 9, 13), bool)
    table = []
    with (
        np.load(fit.RAW) as trained,
        np.load(old.RAW) as teacher,
        np.load(fit.base.old.RAW) as readers,
    ):
        cases = readers["cases"]
        np.testing.assert_array_equal(cases, np.array(list(np.ndindex(4, 2, 2, 2))))
        for b, name in enumerate(old.NAMES):
            x, opposite, _ = fit.read(b)
            for s in range(3):
                scores = []
                for j, features in enumerate((*x, x[5], x[4], opposite)):
                    method = j if j < 6 else 0
                    params = {
                        k: trained[name + "_" + k][s, method]
                        for k in ("w1", "b1", "w2", "b2", "center", "scale")
                    }
                    scores.append(fit.head.predict(params, features))
                np.testing.assert_allclose(
                    scores, trained[name + "_prediction"][s], rtol=0, atol=1e-10
                )
                policies[b, s, :9] = fit.policies(np.stack(scores))
            policies[b, :, 9] = teacher[name + "_policy"][:, -1]
            policies[b, :, VOTE] = policies[b, :, 9]
            policies[b, :, IND] = teacher[name + "_policy"][
                :, old.ARMS.index("individual")
            ]
            np.testing.assert_array_equal(
                policies[b, :, :10], trained[name + "_policy"]
            )
            # Pair lookup by native a0,a1,c0 and kind. This reconstructs the
            # observed layout, never inspecting the true query answer.
            pair = readers[name + "_pair"]
            np.testing.assert_array_equal(pair, fit.base.old.catalog(b, cases))
            idx = cases[:, 2] ^ cases[:, 3]
            table.append(
                np.take_along_axis(pair[:, [0, 4]], idx[None, None, :, None], axis=-1)[
                    ..., 0
                ]
            )
    for d in range(9):
        policies[:, :, IND + 1 + d] = trial.MASK[None] & (
            trial.DEPTH[:, None, None] < d
        )
    return policies, np.stack(table)


def stop(policy, i, fetch):
    length = tool.LENGTH.index(tool.design(i)[2])
    pairs = np.full((20, 2), -1, dtype=np.int8)
    pairs[:12] = np.asarray(fetch(i, "history")).reshape(12, 2)
    hits = pairs[:12, 0] == pairs[:12, 1]
    past = int(hits[:8].sum())
    current = np.full(SHAPE, hits[8:].sum(), np.int64)
    active = np.ones(SHAPE, bool)
    depth = np.zeros(SHAPE, np.int64)
    for d in range(8):
        # Each arm may stop only once. Later observations update active
        # arms only, even if a fixed-depth control asks for more evidence.
        decision = np.take_along_axis(
            policy[..., length, d, past, :], current[..., None], axis=-1
        )[..., 0]
        active &= decision
        if not active.any():
            break
        pairs[12 + d] = fetch(i, "verify", d)
        current[active] += int(pairs[12 + d, 0] == pairs[12 + d, 1])
        depth[active] += 1
    for d in range(9):
        seen = pairs[8 : 12 + d]
        np.testing.assert_array_equal(
            current[depth == d],
            np.full((depth == d).sum(), (seen[:, 0] == seen[:, 1]).sum()),
        )
    return pairs, past, current, depth


def unpack(row, length):
    reports = np.full((length, MAX), -1, np.int8)
    index = 0
    for j in range(length):
        n = row[index]
        if n not in tool.SIZES:
            raise ValueError("Invalid pair count")
        width = 3 + 4 * n
        reports[j, :width] = row[index : index + width]
        index += width
    if index != len(row):
        raise ValueError("Malformed reports")
    return reports


def votes(table, kind, reports):
    k = np.empty((len(reports), *SHAPE))
    for j, row in enumerate(reports):
        n, price, c = map(int, row[:3])
        if n not in tool.SIZES or price not in (0, 1) or c not in (0, 1):
            raise ValueError("Unexpected public query")
        a, b, x, y = row[3 : 3 + 4 * n].astype(int).reshape(n, 4).T
        if (
            not (
                (a + x == 1) & (b + y == 1) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)
            ).all()
            or (row[3 + 4 * n :] != -1).any()
        ):
            raise ValueError("Unexpected pair outcomes or padding")
        keys = 8 * kind + 4 * a + 2 * (a ^ b) + c
        total = np.take(table, keys, axis=-1).sum(-1)
        k[j] = total[..., 0, None]
        k[j, ..., IND] = total[..., 1]
        k[j, ..., VOTE] = (c ^ a ^ b).sum()
    return k


def predict(k, n, past, current, depth):
    if (
        not ((k >= 0) & (k <= n)).all()
        or not ((current >= 0) & (current <= 4 + depth)).all()
    ):
        raise ValueError("Infeasible observations")

    def rise(x):
        v = x[..., None] + np.arange(21)
        v[..., 0] = 1
        return np.cumsum(np.log(v), axis=-1)

    a, b = rise(k), rise(n - k)

    def term(u, v, h):
        first = np.take_along_axis(u, h[None, ..., None], -1)
        second = np.take_along_axis(v, (12 + depth - h)[None, ..., None], -1)
        return (first + second)[..., 0]

    def support(u, v):
        return np.logaddexp(
            np.log(0.8) + term(u, v, past + current),
            np.log(0.2) + term(u, v, 8 - past + current),
        )

    return np.exp(-np.logaddexp(0.0, support(b, a) - support(a, b)))


def episode(policy, table, i, fetch):
    kind, _, length = tool.design(i)
    pairs, past, current, depth = stop(policy, i, fetch)
    reports = unpack(fetch(i, "reports"), length)
    k = votes(table, kind, reports)
    p = predict(k, reports[:, 0, None, None, None], past, current, depth)
    price = PRICE[reports[:, 1], None, None, None]
    flags, p0, p1 = trial.cost._decision(p, price[..., None])
    use = flags[..., 0]
    bits = np.full(length, -1, dtype=np.int8)
    for j in np.flatnonzero(use.any((1, 2, 3))):
        bits[j] = fetch(i, "probe", int(j))[0]
    post = np.where(use, np.where(bits[:, None, None, None] == 1, p1, p0), p)
    if not np.array_equal(p[~use], post[~use]) or not ((post >= 0) & (post <= 1)).all():
        raise ArithmeticError("Invalid update")
    return {
        "pairs": pairs,
        "depth": depth.astype(np.int8),
        "hits": current.astype(np.int8),
    }, {"reports": reports, "probe": bits, "before": p, "inspect": use, "after": post}


def capture(policy, table, fetch):
    group = []
    queries = []
    for i in range(N):
        env, trial_rows = episode(policy, table, i, fetch)
        group.append(env)
        queries.append(trial_rows)
        if (i + 1) % 64 == 0:
            print("sealed", i + 1, int(OFFSET[i + 1]), flush=True)
    raw = {k: np.stack([x[k] for x in group]) for k in group[0]}
    raw.update({k: np.concatenate([x[k] for x in queries]) for k in queries[0]})
    return raw


def replay(policy, table, v):
    data = {
        k: v[k]
        for k in (
            "pairs",
            "depth",
            "hits",
            "reports",
            "probe",
            "before",
            "inspect",
            "after",
        )
    }
    used = set()

    def fetch(i, action, index=0):
        key = (i, action, index)
        if key in used or action not in tool.ACTIONS[:-1]:
            raise ValueError("Repeated or unobserved action")
        used.add(key)
        start, end = OFFSET[i : i + 2]
        if action == "history":
            row = data["pairs"][i, :12].ravel()
        elif action == "verify":
            row = data["pairs"][i, 12 + index]
        elif action == "reports":
            packet = data["reports"][start:end]
            row = packet[packet >= 0]
        elif action == "probe":
            row = np.array([data["probe"][start + index]])
        if (row < 0).any():
            raise ValueError("Missing observation")
        return row.tolist()

    for i in range(N):
        a, b = episode(policy, table, i, fetch)
        for k, val in a.items():
            np.testing.assert_array_equal(data[k][i], val)
        for k, val in b.items():
            np.testing.assert_array_equal(data[k][OFFSET[i] : OFFSET[i + 1]], val)
    return data


def report(collect=False):
    policy, table = load()
    if collect:
        if DEST.exists() or RAW.exists():
            raise FileExistsError("Use replay of the sealed forecast")
        with tool.tools() as fetch:
            raw = capture(policy, table, fetch)
        replay(policy, table, raw)
    else:
        with np.load(RAW) as f:
            raw = replay(policy, table, f)
    selected = raw["probe"] >= 0
    np.testing.assert_array_equal(selected, raw["inspect"].any((1, 2, 3)))
    count = int((raw["pairs"][:, 12:, 0] >= 0).sum())
    native = int(
        24 * N
        + count * 2
        + np.sum(raw["reports"][:, 0] * 4 + 1, dtype=np.int64)
        + selected.sum()
    )
    doc = {
        "run": 5694,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "seeds": fit.SEEDS,
        "names": old.NAMES,
        "prices": tool.PRICES,
        "sizes": tool.SIZES,
        "tools": tool.TOOLS,
        "length": tool.LENGTH,
        "strata": tool.STRATA,
        "environments": N,
        "queries": int(OFFSET[-1]),
        "calls": {
            "history": N,
            "verify": count,
            "reports": N,
            "probe": int(selected.sum()),
        },
        "native": native,
        "meanDepth": raw["depth"].mean(0).tolist(),
        "probeRequests": raw["inspect"].sum(0).tolist(),
        "axes": {
            "pairs": "environment by history(12) then paid checks(8) by predicted,verified",
            "depth": "environment backbone seed arm",
            "hits": "same as depth, total recent hits at stop",
            "reports": "query (n, priceIndex, C0, n ordered pairs a0,a1,b0,b1 then -1 padding)",
            "probe": "query, -1 if no arm requested",
            "before": "query backbone seed arm",
            "inspect": "same as before",
            "after": "same as before",
            "offset": "environment query slice boundaries",
            "meanDepth": "backbone seed arm",
        },
    }
    return doc, dict(**raw, offset=OFFSET)


def freeze(collect=False):
    source.store_results(
        *report(collect),
        DEST,
        (
            "run",
            "registration",
            "source",
            "arms",
            "seeds",
            "names",
            "prices",
            "sizes",
            "length",
            "tools",
        ),
    )
    return check.sha(DEST)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    freeze(parser.parse_args().collect)
