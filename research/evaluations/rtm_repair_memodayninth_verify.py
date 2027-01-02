"""R9137. Verify information sets, read budgets, action outcomes and risk."""

import numpy as np
import rtm_repair_memodayninth_data as data
import rtm_repair_memodayninth_exact as exact
import rtm_repair_memodayreflect_data as source
from rtm_repair_memodayreflect_fit import labels

eq = np.testing.assert_array_equal


def checks(table, plan, obs):
    exact.verify(table, plan)
    # Reconstruct each deterministic arm without calling its selection code.
    analytic = np.zeros((3, 5))
    for ix, p in enumerate(table["posterior"]):
        mass = table["likelihood"][ix].mean()
        allowed = sorted(set(range(32)) - set(table["ranks"][ix]))
        best = max(allowed, key=lambda i: round(float(plan["gain"][ix, i]), 12))
        near = min(allowed, key=lambda i: round(abs(float(p[i]) - 0.5), 12))
        use = best if round(float(plan["gain"][ix, best]), 12) > 0.5 else -1
        eq(plan["choice"][ix], [best, near, allowed[0], use])
        for a, j in enumerate([-1, best, near, allowed[0], use]):
            after = p if j < 0 else plan["after"][ix, j]
            risk = np.minimum(after, 1 - after).sum(-1)
            value = risk if j < 0 else (1 - p[j]) * risk[0] + p[j] * risk[1]
            analytic[:, a] += mass * np.array([value, j >= 0, value + 0.5 * (j >= 0)])
    eq(obs["calls"][..., 0], np.full((16, 4, 64), 8))
    for w, order in enumerate(obs["order"]):
        eq(np.sort(order), np.arange(32))
        line = obs["history"][w][:, order]
        gap = np.abs(np.diff(line, axis=1))
        eq(gap.sum(0), np.ones(31))
        eq(gap.sum(1), np.ones(31))
        address, bits, stages = np.moveaxis(obs["log"][w], -1, 0)
        eq(bits, np.take_along_axis(obs["change"][w], address, axis=-1))
        code = bits @ (1 << np.arange(7, -1, -1))
        eq(obs["code"][w], code)
        eq(stages, np.tile([1, 1, 1, 2, 2, 2, 3, 3], (4, 64, 1)))
        eq(address, order[table["ranks"][code]])
        old = table["posterior"][code]
        eq(obs["decision"][w, :, :, 0][:, :, order], np.round(old, 12) > 0.5)
        for arm in range(4):
            rank = plan["choice"][code, arm]
            stop = rank < 0
            site = order[rank]
            updated = np.take_along_axis(obs["change"][w], site[..., None], axis=-1)[
                ..., 0
            ]
            loc, reply = np.moveaxis(obs["extra"][w, :, :, arm], -1, 0)
            eq(loc, np.where(stop, -1, site))
            eq(reply, np.where(stop, -1, updated))
            eq(obs["calls"][w, :, :, arm + 1], 9 - stop.astype(int))
            p = np.where(stop[..., None], old, plan["after"][code, rank, updated])
            eq(obs["decision"][w, :, :, arm + 1][:, :, order], np.round(p, 12) > 0.5)
    return analytic


def check(table, plan, obs, ref, truth, score):
    exact_prior = checks(table, plan, obs)
    np.testing.assert_allclose(score["prior"], exact_prior, atol=1e-10, rtol=0)
    eq(obs["past"], ref["direction"][0, 0, ::2] > 0)
    miss = obs["decision"] != obs["change"][..., None, :]
    errors = miss.sum(-1)
    eq(errors, score["errors"])
    baseline = truth[None] == (ref["direction"][0, :, :, None] > 0)
    for j, method in enumerate((0, 7, 6)):
        predictions = ref["pred"][0, method]
        correct = np.zeros_like(errors)
        for site in range(32):
            pair = slice(site * 2, 2 * site + 2)
            original = predictions[:, pair]
            actual = baseline[:, pair] ^ obs["change"][
                ..., site, None, None, None, None
            ].astype(bool)
            acted = np.where(
                obs["decision"][..., site, None, None, None], original[::-1], original
            )
            correct += (acted == actual).sum((-3, -2, -1))
        eq(correct, score["hits"][..., j])
    cost = errors + (obs["calls"] - 8) / 2
    eq(cost, score["cost"])
    extra = (obs["calls"][:, :3, :, 4] == 9).mean()
    eq(extra, score["rate"])
    hit = score["hits"][..., 0]
    contrasts = np.stack(
        (
            cost[..., 0] - cost[..., 4],
            cost[..., 1] - cost[..., 4],
            errors[..., 2] - errors[..., 1],
            hit[..., 4] - hit[..., 0],
        ),
        axis=-1,
    )
    sums = contrasts[:, :3].sum((1, 2))
    mean = sums.sum(0) / 3072
    rng = np.random.default_rng(913605)
    freq = np.stack(
        [np.bincount(rng.choice(16, 16), minlength=16) for _ in range(4096)]
    )
    draws = np.sort(freq @ sums, axis=0) / 3072
    bounds = []
    for q in (1, 39):
        i, r = divmod(4095 * q, 40)
        bounds.append(((40 - r) * draws[i] + r * draws[i + 1]) / 40)
    np.testing.assert_allclose(score["ci"], np.stack(bounds, -1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(score["point"], mean, atol=1e-12, rtol=0)
    passed = (mean >= [0.05, 0.05, 0.05, 2]) & (bounds[0] > 0)
    eq(score["selective"], passed[0] and passed[1] and extra <= 0.75)
    eq(score["targeted"], passed[2])
    eq(score["action"], passed[3])
    return {"reproduced": np.array(True), "prior": exact_prior, "point": mean}


def report():
    return {
        "run": 9137,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9121, 9128, 9134, 9135, 9136)],
        "layout": "Reconstruct prior risks, possible ninth posterior updates, dispatch decisions, service actions and primary bootstraps.",
    }, check(
        data.table.read(9128),
        data.read(9134),
        data.read(9135),
        source.read(9121),
        labels(),
        data.read(9136),
    )


if __name__ == "__main__":
    data.io.save(data.file(9137, "verify"), *report())
