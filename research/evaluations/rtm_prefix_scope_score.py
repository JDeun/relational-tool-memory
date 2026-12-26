"""R5880. Price one local check under partial, known or inferred sharing across requests."""

import numpy as np
import rtm_prefix_scope_plan as frozen
import rtm_prefix_score as primary
from rtm_identifier_trial import execute

scope = frozen.scope
io = scope.io
LOCK = frozen.locks.PINS.get(5879)
DEST = scope.data.file(5880, "scope-score")


def enumerate_cost(v, env, events):
    buy = v["buy"]
    checks = v["request"]
    reply = events["reply"]
    truth = events["truth"]
    if checks.dtype != bool or not (checks.reshape(-1, 12, 4).sum(-1) <= 1).all():
        raise ValueError("A tool may have at most one paid check")
    np.testing.assert_array_equal(
        reply, np.where(checks[:, :, None, :], np.arange(2)[:, None], 2)
    )
    np.testing.assert_array_equal(truth[:, 1], 1 - truth[:, 0])
    np.testing.assert_array_equal(truth[1], 1 - truth[0])
    np.testing.assert_array_equal(checks[:, 0], checks[:, 1])
    selected = checks[v["row"], 0].reshape(*buy.shape, 4)
    query = v["index"][:, :, None, None, None, :]
    np.testing.assert_array_equal(
        selected, buy[..., None] & (query[..., None] == np.arange(4))
    )
    # Reversing the historical table complements forecasts and answers, so
    # each branch below has exactly the same squared error in both directions.
    y = truth[0, 0].reshape(12, 4)
    # Archive order is mask, orientation, flip, flattened item. Preserve the
    # flip axis when expanding the 48 items to 12 tools and 4 requests.
    ret = reply[v["row"], 0].reshape(*buy.shape[:-1], 2, 12, 4).swapaxes(-3, -2)
    chosen = np.take_along_axis(ret, query[..., None, None], axis=-1)[..., 0]
    full = []
    for bits in env["bits"]:
        target = truth[0].reshape(2, 12, 4)[bits, np.arange(12)[:, None], np.arange(4)]
        # A question with no purchase receives a sentinel. Both forecasts
        # must coincide in that case, so an arbitrary branch index is safe.
        obs = np.take_along_axis(chosen, bits[query][..., None], axis=-1)[..., 0]
        np.testing.assert_array_equal(obs, np.where(buy, bits[query], 2))
        f = v["forecast"]
        np.testing.assert_array_equal(f[..., 0, :][~buy], f[..., 1, :][~buy])
        pred = np.where((obs == 1)[..., None], f[..., 1, :], f[..., 0, :])
        full.append((((pred - target) ** 2).sum(-1) + scope.PRICE * buy) / 4)
    branches = np.stack(full, -1)
    by_count = np.einsum("ijraktw,rw->ijrakt", branches, env["worlds"])
    verify_risk(v, env, y, by_count)
    tool = np.einsum("ijrakt,rk->ijrat", by_count, env["mass"])
    purchases = np.einsum("ijrakt,rk->ijra", buy, env["mass"])
    return {
        "branch": branches,
        "tool": tool,
        "purchases": purchases,
        "cost": tool.mean(-1),
    }


def verify_risk(v, env, y, actual):
    # Conditional covariance under the true scope, independent of branch replay.
    p = v["p"][:, :, None, None, None, :, :]
    q = scope.Q
    base = q + (1 - 2 * q) * p
    pre = (1 - q) * (base - y) ** 2 + q * (base - (1 - y)) ** 2
    self_item = v["index"][:, :, None, None, None, :, None] == np.arange(4)
    a = np.where(self_item, 1.0, env["rates"][..., None, None]) * v["buy"][..., None]
    r = np.where(self_item, 1.0, env["rho"][:, None, None, None, None])
    gain = (
        q
        * (1 - q)
        * (
            2 * a * r * (1 - 2 * p) * (1 - 2 * y.astype(float))
            - a**2 * (1 - 2 * p) ** 2
        )
    )
    expected = ((pre - gain).sum(-1) + scope.PRICE * v["buy"]) / 4
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def paired(tool):
    # First, compare inferred scope to the five prespecified controls using
    # no-write direct scores. Separately compare three readers at grid scope.
    pooled = tool.mean(axis=2)
    policy = pooled[:, 1, :5] - pooled[:, 1, 5:6]
    read = pooled[:, 1:, 5] - pooled[:, :1, 5]
    diff = np.concatenate([policy, read], axis=1)
    delta = diff.mean(-1)
    se = diff.std(axis=-1, ddof=1) / np.sqrt(12)
    passed = (delta >= 0.005) & (delta - 2 * se > 0)
    return {
        "difference": diff,
        "delta": delta,
        "se": se,
        "pass": passed,
        "decisions": np.array([passed[:, :5].all(), passed[:, 5:].all()]),
    }


def report():
    env = io.load(scope.DEST, frozen.GRID)
    v = io.load(frozen.DEST, LOCK)
    events = execute(v["request"], source=scope.data, digest=primary.OBS)
    raw = enumerate_cost(v, env, events)
    raw.update(paired(raw["tool"]))
    return {
        "run": 5880,
        "registration": scope.REG,
        "source": LOCK,
        "obs": primary.OBS,
        "models": frozen.blend.plan.MODELS,
        "arms": frozen.ARMS,
        "rules": scope.RULES,
        "decisions": raw["decisions"].tolist(),
        "axes": "cost and purchases by model,reader,scope,policy. delta = control cost less candidate cost across tools. controls = five scope policies then direct and external readers. decisions require all controls and models.",
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
