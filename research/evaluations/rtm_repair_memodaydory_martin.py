"""MARTIN. Fresh installation records with a frozen teacher, no validation cases."""

import json

import rtm_repair_memodaydory_finch as f
import rtm_repair_memodaydory_ibis as i
import rtm_repair_memodaydory_wren as w

SEEDS = (1755101, 1755102, 1755103)


def calibrate(seed, repeats=256):
    raw = i.device(seed, repeats)
    fit = w.fit(raw)
    teacher = f.prepare(fit)
    return {"seed": seed, "raw": raw, "fit": fit, "teacher": teacher}


if __name__ == "__main__":
    if len(set(map(i.wiring, SEEDS))) != len(SEEDS):
        raise ArithmeticError("duplicate installations")
    print(json.dumps([calibrate(seed) for seed in SEEDS], sort_keys=True))
