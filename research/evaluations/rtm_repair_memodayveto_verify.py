"""R8496. Independently audit likelihoods, attenuation, states and scores."""

import numpy as np
import rtm_repair_memodayblind_data as training
import rtm_repair_memodaypair_data as pair
import rtm_repair_memodayveto_data as original_data
from rtm_repair_memodayflow_check import _filter, verify
from rtm_repair_memodaythird_slots import errors
from rtm_repair_memodaythird_verify import attenuation
from rtm_repair_memodayveto_live import checks
from rtm_repair_memodayveto_post import verify as verify_extra
from rtm_repair_memodayveto_recount import recount
from rtm_repair_memodayveto_rule import features
from rtm_repair_memodayveto_rule import training as verify_fit


def fits(data, public):
    """Rebuild training masks from past decisions, check losses and gradients."""
    residual = np.empty((2, 3, 3))
    import rtm_repair_memodayrepeat_data as repeat
    import rtm_repair_memodaythird_data as first

    for model in range(2):
        records = [[[] for _ in range(3)] for _ in range(3)]
        for past, start in ((first, 8476), (repeat, 8483)):
            gate = past.read(start)["gate"]
            truth = past.read(start + 5)["target"]
            original = past.read(start + 4)["choice"][model]
            capture = past.read(start + model + 2)
            three, two = capture["slots"][[0, -1]].reshape(2, 8192, 4, 11)
            for j in range(3):
                for path, k in enumerate((0, 4, 8)):
                    a, b = original[j, :, k + 3], original[j, :, k]
                    keep = (a != b) & ((a == truth) | (b == truth))
                    z = capture["logits"][j]
                    np.testing.assert_array_equal(a, z[:, k + 3].argmax(1))
                    np.testing.assert_array_equal(b, z[:, k].argmax(1))
                    x = features(z[:, k + 3], z[:, k], two, three, gate)
                    records[j][path].append((x[keep], b[keep] == truth[keep]))
        for j, paths in enumerate(records):
            for k, row in enumerate(paths):
                x, y = (
                    np.vstack([r[0] for r in row]),
                    np.concatenate([r[1] for r in row]),
                )
                np.testing.assert_array_equal(
                    public["fitCounts"][model, j, k], [len(y) - y.sum(), y.sum()]
                )
                residual[model, j, k] = verify_fit(x, y, public["weights"][model, j, k])
    return residual


def verify_ledger(public, p, length, train):
    """Validate the causal switch, deliberately wrong day and attenuation."""
    c = attenuation(p, length, public["gate"])
    np.testing.assert_allclose(c, public["posterior"], atol=1e-12, rtol=0)
    wrong = public["wrongPrevious"]
    support = train["static"] > 0
    for i in range(len(wrong)):
        if i % length == 0:
            if wrong[i] != -1:
                raise AssertionError("Cross-stream record")
            continue
        expected = next(
            (p["previous"][i] + k) % 4
            for k in range(1, 5)
            if support[i - 1, (p["previous"][i] + k) % 4]
        )
        if expected != wrong[i]:
            raise AssertionError("Unexpected feedback alteration")
    attenuation({**p, "previous": wrong}, length, public["wrongGate"])
    return wrong


def evaluate(data, base, *, echo_audit=None):
    """Replay a seven-run panel against the same frozen training captures."""
    public, policy, score = map(data.read, (base, base + 4, base + 5))
    choice = policy["choice"]
    p = data.panel(public)
    truth = verify(p, *data.TEST, forecast=policy)
    for k, v in truth.items():
        np.testing.assert_array_equal(score[k], v)
    streams, length = data.TEST[1:3]
    train = _filter(p, streams, length, 1 / 32, 0.1, 0.9)
    extra = data.read(base + 1)["extra"]
    rule = None
    additional = {}
    if echo_audit is None:
        verify_extra(public, extra, policy, truth, data.TEST)
        recount(choice, truth["target"], truth["age"], score)
    else:
        rule, additional = echo_audit(data, public, extra, policy, truth, score)
    wrong = verify_ledger(public, p, length, train)
    stats = []
    slot_checks = []
    for j in range(2):
        capture = data.read(base + 2 + j)
        if not np.all(public["selected"][0, capture["sample"]]):
            raise AssertionError("Missing live third-probe check")
        stats.append(
            checks(
                public,
                capture,
                choice[j],
                training.read(8453 + j),
                public["weights"][j],
                rule=rule,
            )
        )
        err = errors(public, extra, capture, pair.read(8384 + j), methods=1)
        if err.shape != (2,) or not np.isfinite(err).all() or err.max() > 0.003:
            raise AssertionError(f"Unexpected memory reconstruction error {err}")
        slot_checks.append(err)
        mask = ~public["selected"][0]
        for offset in (0, 6, 12, 25):
            for idx in range(3 if offset == 25 else 6):
                np.testing.assert_array_equal(
                    choice[j][:, mask, offset + idx], choice[j][:, mask, offset + 2]
                )
    return {
        "run": base + 6,
        "registration": data.REG,
        "sources": [
            data.PINS[n]
            for n in (
                8384,
                8385,
                8453,
                8454,
                *data.HISTORICAL,
                8480,
                8487,
                *((8490,) if echo_audit is not None else ()),
                *range(base, base + 6),
            )
        ],
        "layout": "For each seed: maximum live internal, live external, prefix, correction, disabled, GRU, code and veto score errors, live, prefix and restoration mismatches, flips on feasible corruption and forced ordinary top-token changes. Training gradients verified per model, seed and path. Slot errors include every two and three diagnostic update.",
    }, {
        **additional,
        "checks": np.stack(stats),
        "slotErrors": np.stack(slot_checks),
        "gradient": fits(data, public),
        "corruptions": np.array((wrong != p["previous"]).sum()),
        **{
            k: score[k] for k in ("interval", "delta", "useful", "protect", "intrinsic")
        },
    }


def report():
    return evaluate(original_data, 8490)


if __name__ == "__main__":
    original_data.io.save(original_data.file(8496, "verify"), *report())
