"""R5925. Run the initial ambiguous compound observations before any new checks."""

import rtm_concordance_data as data
import rtm_concordance_trial as trial
import rtm_priority_observe as obs

io = data.io
OBS = "4d8a5cad447b55199baab69d6227e44ec006d6d4e76eb35d540cdfc105ca0d7f"
DEST = data.prior.file(5925, "concordance-alert")


def report():
    logs = trial.observe(data, OBS)
    return {
        "run": 5925,
        "registration": data.REG,
        "observations": OBS,
        "columns": trial.INITIAL_COLUMNS,
        "axes": "observed direction,order,flip,tool. q is posterior code flip probability by compound alert bit.",
    }, {**logs, **obs.model(logs["observed"])}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
