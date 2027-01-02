"""R5695. Score locked local parser actions after committing all forecasts."""

import argparse
import json
from random import Random

import numpy as np
import rtm_carry_online_budget_confirmation_source_stop_forecast as frozen
import rtm_carry_online_budget_confirmation_source_stop_interval as interval

tool, source, check = frozen.tool, frozen.source, frozen.check
REG = frozen.REG
SEAL = "8a40e668a0026860b9f3b0eadef4e077e4b00c0c"
LOCK = "c511077676c8c3159d05d852c0cb4099f737cc69507aa8ceede3aa0d6ad1c471"
DEST = check.ROOT / "rtm-autoresearch-5695-confirmation-source-stop_outcome.json"
RAW = DEST.with_suffix(".npz")
ARMS = frozen.ARMS
OFFSET = frozen.OFFSET
FIELDS = ("before", "after", "probeFraction", "probePrice", "extraPrice", "total")
GATES = ("adaptive", "usesOld", "close", "unique")


def acquire():
    # Outcomes can only be opened in this second execution mode.
    rows = []
    with tool.tools(outcomes=True) as fetch:
        for i in range(frozen.N):
            rows.extend(fetch(i, "targets"))
    y = np.asarray(rows, np.int8)
    if y.shape != (OFFSET[-1],) or not ((y == 0) | (y == 1)).all():
        raise ValueError("Unexpected target collection")
    return y


def check_observed(v, y):
    # Regenerate the environmental draws only after collection. This does
    # not re-execute a parser, nor may its outputs be used by any predictor.
    settings = []
    strata = []
    query = 0
    for i in range(frozen.N):
        q, reverse = tool._settings(i)
        settings.append((q, reverse))
        strata.append(tool.STRATA.index(tool.design(i)))

        def rng(phase, j, i=i):
            return Random(f"rtm/stop/5694/{phase}/{i}/{j}")

        for h in range(20):
            stream = rng("history", h) if h < 12 else rng("verify", h - 12)
            correct = stream.randrange(2)
            p = 1 - q if reverse and h < 8 else q
            prediction = correct ^ (stream.random() >= p)
            if tuple(v["pairs"][i, h]) != (prediction, correct):
                raise ValueError("Historical responses differ from design")
        for j in range(tool.design(i)[2]):
            stream = rng("query", j)
            n = stream.choice(tool.SIZES)
            price, c, r = (stream.randrange(2) for _ in range(3))
            expected = [n, price, c]
            for _ in range(n):
                parity = r ^ (stream.random() >= q)
                a = stream.randrange(2)
                expected.extend((a, a ^ parity, 1 - a, 1 - a ^ parity))
            if (
                v["reports"][query, : len(expected)].tolist() != expected
                or y[query] != c ^ r
            ):
                raise ValueError("Outcome or reports differ from design")
            if v["probe"][query] != -1 and v["probe"][query] != (
                c ^ r ^ (rng("probe", j).random() < 0.12)
            ):
                raise ValueError("Probe differs from design")
            query += 1
    settings = np.array(settings)
    strata = np.array(strata)
    for s in range(32):
        sub = settings[strata == s]
        for rate in tool.RATES:
            a = sub[sub[:, 0] == rate, 1]
            if len(a) != 5 or a.sum() != 1:
                raise ArithmeticError("Unbalanced generator")
    return settings, strata


def level(x, offsets=OFFSET):
    # Use means within environments, never treating their queries as
    # independent experimental units.
    weights = np.diff(offsets)
    if x.shape[0] != offsets[-1] or not (weights > 0).all() or offsets[0] != 0:
        raise ValueError("Bad environment offsets")
    return np.add.reduceat(x, offsets[:-1], axis=0) / weights.reshape(
        (-1,) + (1,) * (x.ndim - 1)
    )


def metrics(v, y):
    truth = y[:, None, None, None]
    before = level((v["before"] - truth) ** 2)
    after = level((v["after"] - truth) ** 2)
    fraction = level(v["inspect"].astype(float))
    probe_price = level(
        v["inspect"] * frozen.PRICE[v["reports"][:, 1], None, None, None]
    )
    extra_price = (
        frozen.trial.sweep.PRICE * v["depth"] / np.diff(OFFSET)[:, None, None, None]
    )
    total = after + probe_price + extra_price
    if not np.isfinite(total).all() or not (total >= 0).all():
        raise ArithmeticError("Invalid episode score")
    return np.stack((before, after, fraction, probe_price, extra_price, total), axis=-1)


def gates(difference, *, strict=False):
    compare = np.greater if strict else np.greater_equal

    def all_controls(names, threshold):
        return compare(
            difference[..., [ARMS.index(a) - 1 for a in names]], threshold
        ).all(-1)

    return np.stack(
        (
            all_controls([f"fixed{i}" for i in range(9)], 0.0001),
            all_controls(("recent", "oldOff"), 0.001),
            compare(difference[..., ARMS.index("teacher") - 1], -0.001),
            all_controls(
                ("vote", "teacher", "direct", "preMLP", "coefficients", "main"), 0.0001
            ),
        ),
        axis=-1,
    )


def report(collect):
    source.prev.verify(frozen.DEST, LOCK)
    if collect and (DEST.exists() or RAW.exists()):
        raise FileExistsError("Replay existing outcomes")
    if frozen.freeze() != LOCK:
        raise ValueError("Forecast replay mismatch")
    with np.load(frozen.RAW) as f:
        v = {
            k: f[k]
            for k in (
                "pairs",
                "reports",
                "probe",
                "depth",
                "inspect",
                "before",
                "after",
            )
        }
        np.testing.assert_array_equal(f["offset"], OFFSET)
    if collect:
        y = acquire()
    else:
        with np.load(RAW) as f:
            y = f["target"]
    settings, strata = check_observed(v, y)
    scores = metrics(v, y)
    draws, summary = interval.bootstrap(scores[..., 5], strata)
    values = scores.mean(0)
    np.testing.assert_allclose(
        summary["gain"], values[..., 1:, 5] - values[..., :1, 5], rtol=0, atol=1e-12
    )
    point = gates(summary["gain"])
    simultaneous = gates(summary["familyLo"], strict=True)
    length = np.diff(OFFSET)
    by_length = np.stack([scores[length == n].mean(0) for n in tool.LENGTH])
    by_stratum = np.stack([scores[strata == s].mean(0) for s in range(32)])
    by_regime = np.stack([scores[settings[:, 1] == s].mean(0) for s in (0, 1)])
    action_count = frozen.N + int((v["probe"] >= 0).sum())
    origin = json.loads(frozen.DEST.read_text())
    if origin["calls"]["probe"] + frozen.N != action_count:
        raise ArithmeticError("Mismatched probe requests")
    doc = dict(
        run=5695,
        registration=REG,
        seal=SEAL,
        source=LOCK,
        arms=ARMS,
        names=frozen.old.NAMES,
        seeds=frozen.fit.SEEDS,
        fields=FIELDS,
        gates=GATES,
        length=tool.LENGTH,
        draws=len(draws),
        seed=569500,
        native=origin["native"] + len(y),
        calls=dict(**origin["calls"], targets=frozen.N),
        environments=frozen.N,
        queries=len(y),
        mean=values.tolist(),
        point=point.tolist(),
        simultaneous=simultaneous.tolist(),
        **{k: x.tolist() for k, x in summary.items()},
        axes={
            "scores": "environment backbone seed arm field",
            "byLength": "length backbone seed arm field",
            "byRegime": "stay/reverse backbone seed arm field",
            "byStratum": "stratum backbone seed arm field",
            "gain": "backbone seed control (all but hidden) minus hidden",
            "raw": "resample backbone seed control",
            "settings": "environment by accuracy and reversal flag, for post-scoring audit only",
            "point": "backbone seed gate",
            "simultaneous": "backbone seed gate using 95% family lower band",
            "target": "query in the committed forecast order",
        },
    )
    raw = dict(
        target=y,
        scores=scores,
        raw=draws,
        settings=settings,
        strata=strata,
        byLength=by_length,
        byRegime=by_regime,
        byStratum=by_stratum,
        point=point,
        simultaneous=simultaneous,
        **summary,
    )
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    source.store_results(
        *report(args.collect),
        DEST,
        (
            "run",
            "registration",
            "source",
            "seal",
            "names",
            "seeds",
            "arms",
            "fields",
            "gates",
            "length",
            "seed",
            "draws",
        ),
    )
