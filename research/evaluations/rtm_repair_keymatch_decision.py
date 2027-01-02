"""R6822. Screen internal matching on paired, language-stratified requests."""

import numpy as np
import rtm_repair_keymatch_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6822, "decision")
STRONG = ("tangent", "average", "neutral", "lexical", "uniform")
PRED = ("off", "neutral", "bad")
SEED = 681704
REPS = 10_000
EPS = 1e-12
SHAPE = (2, 11, 48, 2, 2, 16)
CASES = 48 * 2 * 2 * 16


def ids(names):
    return [src.ARMS.index(name) for name in names]


def interval(draws):
    return np.quantile(draws, [0.025, 0.975], axis=0)


def summarize(path, choice, pairs):
    if (
        path.shape != SHAPE
        or choice.shape != SHAPE
        or path.dtype.kind != "f"
        or not np.isfinite(path).all()
        or path.min() < 0
        or path.max() > 1
        or not np.isin(choice, (-1, 0, 1)).all()
        or pairs.shape != (6, 2, 2, 2)
        or pairs.dtype.kind not in "iu"
        or not np.array_equal(np.sort(pairs.ravel()), np.arange(48))
    ):
        raise ValueError("Expected signed actions and one occurrence of each request")
    internal = src.ARMS.index("internal")
    direct = ids(STRONG)
    # Keep opposite-priority prompts in the same unit, even after row shuffling.
    index = pairs.transpose(1, 0, 2, 3).reshape(2, 12, 2)
    requests = path.mean((3, 4, 5), dtype=np.float64)
    levels = requests[:, :, index].mean(-1)
    language_rate = levels.mean(-1)
    rate = language_rate.mean(-1)
    delta = levels[:, internal : internal + 1] - levels
    language_lead = delta.mean(-1)
    lead = language_lead.mean(-1)
    best = np.take(direct, rate[:, direct].argmax(axis=1))
    advantage = rate[:, internal] - rate[:, direct].max(1)
    # Both models and all readers share sampled pair counts within each language.
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(12, np.full(12, 1 / 12), size=(REPS, 2))
    by_language = np.einsum("blp,malp->bmal", counts, delta) / 12
    draws = by_language.mean(-1)
    # The smallest gap selects the highest control score after averaging languages.
    best_gap = draws[:, :, direct].min(-1)
    different = choice != choice[:, internal : internal + 1]
    count = different.sum((2, 3, 4, 5))
    return {
        "rate": rate,
        "languageRate": language_rate,
        "lead": lead,
        "interval": interval(draws),
        "languageLead": language_lead,
        "best": best,
        "advantage": advantage,
        "advantageInterval": interval(best_gap),
        "guard": language_lead[:, direct],
        "guardInterval": interval(by_language[:, :, direct]),
        "disagreement": count,
        "upper": 0.4275 * count / CASES,
        "restored": count[:, src.ARMS.index("restored")] == 0,
    }


def decide(lead, advantage, band, guard, restored):
    if (
        lead.shape != (2, 11)
        or advantage.shape != (2,)
        or band.shape != (2, 2)
        or guard.shape != (2, len(STRONG), 2)
        or restored.shape != (2,)
        or restored.dtype.kind != "b"
        or any(
            not np.isfinite(z).all() or np.abs(z).max() > 1 + EPS
            for z in (lead, advantage, band, guard)
        )
        or (band[0] > band[1]).any()
    ):
        raise ValueError("Invalid paired contrasts or restoration flags")
    gain = advantage >= 0.01 - EPS
    positive = band[0] > 0
    off = lead[:, src.ARMS.index("off")] >= 0.03 - EPS
    protect = guard >= -0.005 - EPS
    passed = gain & positive & off & restored & protect.all((1, 2))
    return {
        "gain": gain,
        "positive": positive,
        "offPass": off,
        "protect": protect,
        "modelPass": passed,
        "screen": np.asarray(passed.all()),
        "predictions": lead[:, ids(PRED)] > EPS,
    }


def report():
    audit = io.load(src.file(6821, "verify"), PINS[6821])
    flags = np.asarray(audit.get("passed"))
    if flags.dtype.kind != "b" or not flags.size or not flags.all():
        raise ValueError("Missing or failed verification")
    score = io.load(src.file(6820, "score"), PINS[6820])
    out = summarize(score["path"], score["choice"], score["pairs"])
    out.update(
        decide(
            out["lead"],
            out["advantage"],
            out["advantageInterval"],
            out["guard"],
            out["restored"],
        )
    )
    return {
        "run": 6822,
        "registration": REG,
        "sources": [PINS[n] for n in (6818, 6819, 6820, 6821)],
        "freeze": [PINS[6818], PINS[6819]],
        "models": src.MODELS,
        "arms": src.ARMS,
        "strong": STRONG,
        "predictions": PRED,
        "cases": CASES,
        "seed": SEED,
        "replicates": REPS,
        "layout": (
            "Rate, lead, disagreement and upper by model and arm. LanguageRate and "
            "languageLead append language. Lead is internal minus each arm. Best uses "
            "full reader indices. Advantage subtracts the highest strong control, "
            "reselected per draw after averaging both languages. Intervals prepend "
            "lower and upper 95% percentile bounds from 12 matched opposite-priority "
            "pairs resampled within each language. Damage, populations and paths stay "
            "fixed. Disagreement counts unequal signs including ties over 3072 decisions. "
            "Upper is 0.4275 times that fraction. Each model needs advantage >= 0.01 "
            "with positive lower bound, off gain >= 0.03, exact restoration and guard "
            ">= -0.005 per strong reader and language. Predictions test positive gains "
            "over off, neutral and corrupted history per model."
        ),
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
