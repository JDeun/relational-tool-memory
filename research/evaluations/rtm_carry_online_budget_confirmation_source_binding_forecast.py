"""R5666. Collect non-target observations and commit predictions before scoring."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_binding as old
import rtm_carry_online_budget_confirmation_source_binding_policy as policy
import rtm_carry_online_budget_confirmation_source_binding_tool as tool
import torch

source, check = old.source, old.check
REG = old.REG
LOCK = "41bcf2a175247ff9d7a640029ee100f88e4e955c6bc8c5f760e0a8a257c2c807"
DEST = check.ROOT / "rtm-autoresearch-5666-confirmation-source-binding_forecast.json"
RAW = DEST.with_suffix(".npz")
ARMS = (*old.ARMS[:4], "neutral", "direct")
SEEDS = old.SEEDS
ACTIONS = ("skip", "audit", "probe")
HISTORY = tool.ACTIONS[:5]
N = tool.EPISODES


def identity(k, events):
    # Compare membership and actual bit values; learned writers receive no derived relation bit.
    return k, tuple((x.group, x.descriptor[4], x.rejected) for x in events)


def observed(k, bits, exchange):
    a0, a1, b0, b1, c0 = map(int, bits)
    if (
        a0 + b0 != 1
        or a1 + b1 != 1
        or any(t not in (0, 1) for t in (a0, a1, b0, b1, c0))
    ):
        raise ValueError("Malformed observed history")
    values = []
    for cell, source_pair in enumerate(((a0, b0), (a1, b1))):
        order = np.argsort(source_pair)
        for rejected, group in enumerate(order):
            name = "AB"[int(group) ^ (cell * int(exchange))]
            values.append(
                old.Observation(
                    str(cell) + str(rejected), name, old.descriptor(k, cell), rejected
                )
            )
    values.append(old.Observation("c", "C", old.descriptor(k, 0), c0))
    return identity(k, values)


@torch.no_grad()
def catalog():
    source.prev.verify(old.DEST, LOCK)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = np.empty((len(SEEDS), 4, 32))
    with np.load(old.RAW) as f:
        np.testing.assert_array_equal(f["cases"], old.CASES)
        np.testing.assert_array_equal(f["arms"], old.ARMS)
        for j, seed in enumerate(SEEDS):
            for col, method in enumerate(old.TRAIN):
                m = old.make(seed, method)
                weights = {
                    k: torch.from_numpy(f[f"s{j}_{method}_" + k])
                    for k in m.state_dict()
                }
                m.load_state_dict(weights, strict=True)
                inp, q, _ = old.batch(m, method)
                state = m.write_state(*inp)
                result[j, col] = m.read_state(state, q).sigmoid().squeeze(-1).numpy()
                if not col:
                    removed = state._replace(
                        relations=torch.zeros_like(state.relations)
                    )
                    result[j, 3] = (
                        m.read_state(removed, q).sigmoid().squeeze(-1).numpy()
                    )
            np.testing.assert_array_equal(result[j], f[f"s{j}_probabilities"][:4])
    return {
        identity(k, old.observations(k, a, r, c)): result[:, :, i]
        for i, (k, a, r, c) in enumerate(old.CASES)
    }


def decide(models, design, history):
    k, _, eps, delta, price = design
    u = np.empty((len(SEEDS), len(ARMS), 2))
    for swap in (0, 1):
        u[:, :4, swap] = models[observed(k, history, swap)]
    u[:, 4] = 0.5
    a0, a1, _, _, c = map(int, history)
    direct = c ^ a0 ^ a1
    u[:, 5] = [direct, 1 - direct]
    table, risk, action = policy.choose(u, eps, delta, price, c)
    return u, table, risk, action


def seal(fetch, models, verbose=False):
    raw = {
        "history": np.empty((N, 5), np.int8),
        "feedback": np.full((N, 2), -1, np.int8),
    }
    shape = (N, len(SEEDS), len(ARMS))
    for k, width in (("u", 2), ("table", 5), ("risk", 3)):
        raw[k] = np.empty((*shape, width))
    raw["choice"] = np.empty(shape, np.int8)
    raw["after"] = np.empty(shape)
    raw["spent"] = np.empty(shape)
    for i in range(N):
        design = tool.design(i)
        row = [fetch(i, k) for k in HISTORY]
        raw["history"][i] = row
        u, table, risk, choice = decide(models, design, row)
        for key, t in (("u", u), ("table", table), ("risk", risk), ("choice", choice)):
            raw[key][i] = t
        audit = fetch(i, "audit") if (choice == 1).any() else -1
        probe = fetch(i, "probe") if (choice == 2).any() else -1
        raw["feedback"][i] = audit, probe
        # Strip feedback not paid for by this arm before any decision is resolved.
        bad = np.where(choice == 1, int(audit != row[1]), -1)
        sensor = np.where(choice == 2, probe, -1)
        raw["after"][i] = policy.resolve(table, choice, bad, sensor)
        raw["spent"][i] = np.choose(choice, [0.0, policy.AUDIT_COST, design[-1]])
        if verbose and (i + 1) % 256 == 0:
            print(i + 1, flush=True)
    return raw


def replay(f, models):
    history, feedback = f["history"], f["feedback"]
    used = set()

    def fetch(i, action):
        key = (i, action)
        if key in used or action not in tool.ACTIONS[:-1]:
            raise ValueError("Wrong action")
        used.add(key)
        value = int(
            history[i, HISTORY.index(action)]
            if action in HISTORY
            else feedback[i, ACTIONS.index(action) - 1]
        )
        if value not in (0, 1):
            raise ValueError("Unobserved call")
        return value

    raw = seal(fetch, models)
    for key, v in raw.items():
        np.testing.assert_array_equal(v, f[key])
    return raw


def report(collect):
    models = catalog()
    if collect:
        if DEST.exists() or RAW.exists():
            raise FileExistsError("Use replay for existing capture")
        with tool.tools() as fetch:
            raw = seal(fetch, models, True)
        replay(raw, models)
    else:
        with np.load(RAW) as f:
            raw = replay(f, models)
    doc = {
        "run": 5666,
        "registration": REG,
        "source": LOCK,
        "seeds": SEEDS,
        "arms": ARMS,
        "actions": ACTIONS,
        "history": HISTORY,
        "episodes": N,
        "strata": tool.STRATA,
        "sentinelError": policy.FLIP,
        "auditCost": policy.AUDIT_COST,
        "extraCalls": (raw["feedback"] >= 0).sum(0).tolist(),
        "counts": np.stack(
            [(raw["choice"] == a).sum(0) for a in range(3)], -1
        ).tolist(),
        "axes": {
            "history": "episode (a0,a1,b0,b1,c0)",
            "feedback": "episode (audit,probe), -1 if unused",
            "u": "episode seed arm (reported,exchanged)",
            "table": "episode seed arm (prior,auditGood,auditBad,probe0,probe1)",
            "risk": "episode seed arm action",
            "choice": "episode seed arm",
            "spent": "same as choice",
            "after": "same as choice",
            "counts": "seed arm action",
            "extraCalls": "(audit,probe)",
            "strata": "kind transport linkError drift probeCost",
        },
    }
    return doc, raw


def freeze(collect=False):
    source.store_results(
        *report(collect),
        DEST,
        ("run", "registration", "source", "seeds", "arms", "actions"),
    )
    return check.sha(DEST)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    freeze(parser.parse_args().collect)
