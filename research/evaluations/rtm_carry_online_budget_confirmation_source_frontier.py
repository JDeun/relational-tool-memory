"""R5648. Estimate the population value of switching, never available at inference."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_regimes as old
import rtm_carry_online_budget_confirmation_source_switch_frontier as front

check, prev = old.check, old.prev
REG = "2b9b3f9c3c75357b42d5bea8cd2d0b26975279f3"
LOCK = "e6bb831c160832b84275b2d5a371993ed84d25d51a43c2d9fbf41e5d152a1924"
DEST = check.ROOT / "rtm-autoresearch-5648-confirmation-source-frontier.json"
RAW = DEST.with_suffix(".npz")
ARMS = ("hidden", "preMLP", "direct", "off", "counts", "teacher", "broad")
COLUMNS = [old.ARMS.index(k) for k in ARMS]
RESET = old.ARMS.index("reset")
IGNORE = old.ARMS.index("ignore")


def common(info):
    a, b = info[..., :2].mean((1, 2)).transpose(2, 0, 1)
    lam = np.divide(b, a, out=np.zeros_like(b), where=a > 0).clip(0, 1)
    return np.stack([a, b, lam, 2 * lam * b - lam**2 * a], axis=-1)


def diagnostic(info):
    single = common(info)
    conditional = info[..., 3].mean((1, 2))
    if not (conditional >= single[..., 3] - 1e-12).all():
        raise ArithmeticError("Condition-specific optimum worse than common optimum")
    doc = {
        "common": single.tolist(),
        "conditionalSaving": conditional.tolist(),
        "passes": (conditional >= 0.0001).sum(0).tolist(),
        "possible": bool((conditional[:, 0] >= 0.0001).all()),
        "familyMean": info.mean((0, 2)).tolist(),
        "byCell": info.mean(0).tolist(),
    }
    return doc, single


def evaluate(f, name, price):
    probs = f[name + "_predictions"][:, 1]
    src = f[name + "_scores"][:, 1]
    laws, rates, actual = f["laws"], f["fitted"], f["actual"]
    panels = np.zeros((3, 4, 4, len(ARMS), 17, 3))
    diagnostics = np.zeros((3, 4, 4, len(ARMS), 4))
    for i, a, b in np.ndindex(3, 4, 4):
        panels[i, a, b], diagnostics[i, a, b] = front.evaluate(
            laws[a, b], probs[i, RESET], probs[i, COLUMNS], rates[i], actual[b], price
        )
    np.testing.assert_allclose(
        panels[..., 0, :],
        np.broadcast_to(src[:, :, :, RESET : RESET + 1], panels[..., 0, :].shape),
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        panels[..., -1, :], src[:, :, :, COLUMNS, :], atol=1e-12, rtol=0
    )
    doc, shared = diagnostic(diagnostics)
    return doc, {"scores": panels, "diagnostics": diagnostics, "common": shared}


def report():
    prev.verify(old.DEST, LOCK)
    cost = json.loads(old.DEST.read_text())["cost"]
    doc = {
        "run": 5648,
        "registration": REG,
        "source": LOCK,
        "arms": ARMS,
        "fields": prev.score.FIELDS,
        "families": old.FAMILIES,
        "rates": old.RATES,
        "grid": front.GRID.tolist(),
        "diagnostics": front.FIELDS,
        "cost": cost,
        "axes": {
            "scores": "seed family rate arm strength field",
            "diagnostics": "seed family rate arm (A,B,optimum,saving)",
            "common": "seed arm diagnostic",
            "conditionalSaving": "seed arm",
            "passes": "arm",
            "familyMean": "family arm diagnostic",
            "byCell": "family rate arm diagnostic",
        },
    }
    raw = {}
    with np.load(old.RAW) as f:
        np.testing.assert_array_equal(f["arms"], old.ARMS)
        for name in check.MODELS:
            doc[name], arrays = evaluate(f, name, cost)
            raw.update({name + "_" + key: val for key, val in arrays.items()})
    doc["possible"] = all(doc[n]["possible"] for n in check.MODELS)
    return doc, raw


def store_results(doc, raw, path, keys):
    archive = path.with_suffix(".npz")
    prev.old.check_arrays(archive, {**{k: doc[k] for k in keys}, **raw})
    doc["raw"] = check.sha(archive)
    buf = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    if not path.exists():
        with path.open("x") as fp:
            fp.write(buf)
    if path.read_text() != buf:
        raise ValueError("Different replay")
    print(check.sha(path))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    store_results(
        *report(),
        DEST,
        (
            "run",
            "registration",
            "arms",
            "families",
            "rates",
            "fields",
            "diagnostics",
            "grid",
        ),
    )
