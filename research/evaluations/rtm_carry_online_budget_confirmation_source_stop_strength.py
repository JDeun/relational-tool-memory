"""R5700. Use the strength of history when its direction is unidentified."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_blind as blind
import torch

check, source, old, trial = blind.check, blind.source, blind.old, blind.trial
cohort = blind.cohort
pop, frozen = cohort.pop, cohort.frozen
fit = frozen.fit
REG = "0b5ee340db5d8ac7fd0246a40bf01e3edf67585c"
LOCK = "e05145e02b710e563093106cec7de6c1d3e6eed0c6d7da800eba464abf4746df"
DEST = check.ROOT / "rtm-autoresearch-5700-confirmation-source-stop_strength.json"
RAW = DEST.with_suffix(".npz")
SEEDS = (570000, 570001, 570002)
LAWS = (
    *blind.LAWS,
    np.array([0.04, 0.14, 0.27, 0.34, 0.48, 0.52, 0.66, 0.73, 0.86, 0.96]),
)
RATES = np.concatenate(LAWS)
ARMS = (
    "strength",
    "signed",
    "stopRecent",
    "bothRecent",
    "directFeatures",
    "teacherInternal",
    "vote",
    "recentVote",
    "original",
)
TRAINED = ("strength", "signed", "recent", "directFeatures")
GATES = (
    "strength",
    "agreement",
    "symmetry",
    "beatsRecent",
    "stopBenefit",
    "directionBenefit",
    "beatsDirectFeatures",
    "beatsVote",
    "unique",
)
ROWS = fit.live.rows()


def mapping(rows):
    # Collapsing i and 8-i preserves whether the old record is near chance.
    # Every row references a single previously measured block evaluation.
    lookup = {tuple(x): i for i, x in enumerate(rows)}
    folded = rows.copy()
    folded[:, 2] = 4 + abs(rows[:, 2] - 4)
    index = np.array([lookup[tuple(x)] for x in folded])
    opposite = np.array([lookup[l, d, 8 - i, j] for l, d, i, j in rows])
    np.testing.assert_array_equal(index, index[opposite])
    np.testing.assert_array_equal(index, index[index])
    np.testing.assert_array_equal(rows[:, [0, 1, 3]], rows[index][:, [0, 1, 3]])
    return index, opposite


def teaching(include_old):
    q, w = old.uniform(18)
    # Old hits with probability 1/2 independent of q contain no information.
    # This computes the benchmark policy for access to recent hits only.
    if include_old:
        points = trial.support(q, w)
        points[:, 2] = np.tile(w * 0.5, 2)
    else:
        points = np.column_stack((np.full_like(q, 0.5), q, w))
    stop, hit, root, _ = trial.terminal(points)
    value, action, future = trial.solve(stop, hit)
    target = (stop[fit.ACTIVE] - future[:, fit.ACTIVE]).ravel()
    np.testing.assert_array_equal(fit.policies(target[None])[0], action)
    index, _ = mapping(ROWS)
    np.testing.assert_allclose(target, target[index], rtol=0, atol=1e-12)
    if not include_old:
        np.testing.assert_allclose(
            stop, np.broadcast_to(stop[:, :1], stop.shape), rtol=0, atol=1e-12
        )
    return target, np.einsum("lij,ij->l", value[:, 0, :, :5], root)


def train(features, targets, seed, previous):
    x, _, restored = features
    index, opposite = mapping(ROWS)
    np.testing.assert_array_equal(fit.TRAIN[index], fit.TRAIN)
    inputs = (x[0, index], x[0], x[5], x[3, index])
    truth = targets[[0, 0, 1, 0]]
    models = [
        fit.head.fit(row, t, fit.TRAIN, seed)
        for row, t in zip(inputs, truth, strict=True)
    ]
    outputs = {key: np.stack([model[key] for model in models]) for key in models[0]}
    p = outputs["prediction"]
    recovered = fit.head.predict(models[0], restored[index])
    np.testing.assert_allclose(p[0], recovered, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(p[0] > 0, recovered > 0)
    np.testing.assert_array_equal(p[0] > 0, p[0, opposite] > 0)
    outputs["restore"] = np.max(abs(p[0] - recovered))
    outputs["accuracy"] = np.stack(
        [((p[:, s] > 0) == (truth[:, s] > 0)).mean(1) for s in (fit.TRAIN, ~fit.TRAIN)],
        -1,
    )
    outputs["policy"] = np.concatenate(
        (
            fit.policies(np.vstack((p[[0, 1, 2, 2, 3]], targets[[0, 0, 1]]))),
            previous[None],
        )
    )
    outputs["flips"] = ((p[:, opposite] > 0) != (p > 0)).sum(1)
    return outputs


def neutral(table):
    # q and regime only weight realized outcomes when computing the score.
    total = np.zeros((len(cohort.D), len(RATES)))
    for n in cohort.tool.SIZES:
        k, w = pop.support(n, table, RATES)
        p = cohort.posterior(cohort.likelihood(k, n), 0.5)
        use, p0, p1 = trial.cost._decision(p, frozen.PRICE)
        cost = (use * frozen.PRICE).mean(-1)
        take = use.mean(-1)
        for y in (0, 1):
            prob = 0.12 + 0.76 * y
            checked = (1 - prob) * (p0 - y) ** 2 + prob * (p1 - y) ** 2
            loss = cost + take * checked + (1 - take) * (p - y) ** 2
            total += loss.T @ w[:, y] / len(cohort.tool.SIZES)
    return total


def evaluate(table, policy, vote, recent_vote):
    process = old.propagate(policy, RATES)
    other = pop.utility(table, RATES, ("recent", "mix"))
    values = np.broadcast_to(
        neutral(table), (len(ARMS), len(cohort.D), len(RATES))
    ).copy()
    values[3] = other["recent"]
    values[6] = vote
    values[7] = recent_vote
    values[8] = other["mix"]
    count = process @ cohort.D.astype(float)
    total = (
        np.einsum("alrqh,ahq->alrq", process, values, optimize=True)
        + count * old.COST[None, :, None, None]
    )
    np.testing.assert_array_equal(count[2], count[3])
    np.testing.assert_array_equal(count[5], count[6])
    np.testing.assert_allclose(
        total[[3, 7], :, 0], total[[3, 7], :, 1], rtol=0, atol=1e-12
    )
    return total, count


def grouped(x):
    return np.stack(
        [
            part.mean(-1)
            for part in np.split(x, np.cumsum(list(map(len, LAWS)))[:-1], axis=-1)
        ],
        axis=2,
    )


def summarize(v, accuracy):
    # axes backbone seed law arm length regime
    mean = v.mean((-1, -2))
    delta = mean - mean[..., :1]
    symmetry = np.max(abs(v[:, :, :, 0, :, 0] - v[:, :, :, 0, :, 1]), axis=-1) <= 1e-10
    agreement = np.broadcast_to(accuracy[:, :, 0, 1, None] >= 0.90, symmetry.shape)
    recent = (delta[..., [3, 7]] >= 0.0001).all(-1)
    ok = recent & symmetry & agreement
    flags = np.stack(
        (
            ok,
            agreement,
            symmetry,
            recent,
            delta[..., 2] >= 0.0001,
            delta[..., 1] >= 0.0001,
            delta[..., 4] >= 0.0001,
            delta[..., 6] >= 0.0001,
            (delta[..., [4, 6]] >= 0.0001).all(-1),
        ),
        -1,
    )
    return mean, flags


def report():
    torch.set_num_threads(1)
    source.prev.verify(blind.DEST, LOCK)
    source.prev.verify(frozen.DEST, pop.local.LOCK)
    source.prev.verify(pop.DEST, cohort.LOCK)
    previous, read = frozen.load()
    targets, training = (
        np.stack(x) for x in zip(teaching(True), teaching(False), strict=True)
    )
    all_runs = []
    for b in range(2):
        features = fit.read(b)
        for s, seed in enumerate(SEEDS):
            all_runs.append(train(features, targets, seed, previous[b, s, 0]))
            print(old.NAMES[b], seed, all_runs[-1]["accuracy"][0], flush=True)
    raw = {
        k: np.stack([x[k] for x in all_runs]).reshape(2, 3, *np.shape(all_runs[0][k]))
        for k in all_runs[0]
    }
    direct = np.asarray([r ^ c for _, _, r, c in np.ndindex(4, 2, 2, 2)], float)
    vote = neutral(direct)
    recent_vote = pop.utility(direct, RATES, ("recent",))["recent"]
    scores = np.empty((2, 3, len(ARMS), 4, 2, len(RATES)))
    depth = np.empty_like(scores)
    for b, s in np.ndindex(2, 3):
        scores[b, s], depth[b, s] = evaluate(
            read[b, s, 0], raw["policy"][b, s], vote, recent_vote
        )
    if not (np.isfinite(scores) & (scores >= 0)).all():
        raise ArithmeticError("Invalid policy cost")
    with np.load(pop.RAW) as f:
        np.testing.assert_allclose(
            scores[:, :, 8, :, :, : len(pop.Q)],
            f["scores"][:, :, 0],
            atol=1e-12,
            rtol=0,
        )
    data = grouped(scores)
    mean, point = summarize(data, raw["accuracy"])
    limits = []
    for i, q in enumerate(LAWS):
        bound = blind.oracle(q, 0.5)[0]
        if (data[:, :, i].mean(-1) < bound - 1e-10).any():
            raise ArithmeticError("Exceeded oracle performance")
        limits.append(bound)
    limits = np.stack(limits)
    with np.load(blind.RAW) as f:
        for i in range(3):
            np.testing.assert_allclose(
                limits[i], f["backward" + str(i)][0], atol=1e-12, rtol=0
            )
    weighted = data[:, :, 0].mean(-2) @ np.array([0.8, 0.2])
    maxdiff = float(abs(scores[:, :, 0, :, 0] - scores[:, :, 0, :, 1]).max())
    raw.update(
        targets=targets,
        training=training,
        scores=scores,
        depth=depth,
        grouped=data,
        mean=mean,
        point=point,
        limits=limits,
        weighted=weighted,
        folded=mapping(ROWS)[0],
        rows=ROWS,
        train=fit.TRAIN,
    )
    doc = {
        "run": 5700,
        "registration": REG,
        "source": LOCK,
        "names": old.NAMES,
        "seeds": SEEDS,
        "inputSeeds": fit.SEEDS,
        "arms": ARMS,
        "trained": TRAINED,
        "length": cohort.tool.LENGTH,
        "gates": GATES,
        "rates": RATES.tolist(),
        "lawSizes": list(map(len, LAWS)),
        "limits": limits.tolist(),
        "mean": mean.tolist(),
        "point": point.tolist(),
        "weighted": weighted.tolist(),
        "maxDifference": maxdiff,
        "accuracy": raw["accuracy"].tolist(),
        "flips": raw["flips"].tolist(),
        "restore": raw["restore"].tolist(),
        "axes": {
            "scores": "backbone seed arm length stay/reverse rate",
            "depth": "expected number of extra verifications, like scores",
            "grouped": "backbone seed law arm length stay/reverse",
            "mean": "backbone seed law arm",
            "weighted": "R5696 80/20 weighting over law zero, backbone seed arm",
            "point": "backbone seed law gate",
            "policy": "backbone seed arm length depth oldHits recentHits",
            "prediction": "backbone seed trained row",
            "accuracy": "backbone seed trained even/odd",
            "flips": "changed stop decisions on flipping old hits",
            "targets": "neutral and recent direct scores by row",
            "training": "teacher cost by teacher and length",
            "limits": "law and length with rate distribution revealed",
            "rows": "reuse length, depth, old, recent",
            "folded": "row index for input with old hits canonicalized",
        },
    }
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "source",
            "names",
            "seeds",
            "inputSeeds",
            "arms",
            "trained",
            "length",
            "gates",
            "rates",
            "lawSizes",
        ),
    )
