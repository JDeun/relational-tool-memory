"""Read-only replay of R6879–7398 from the eighty-one frozen backbone captures."""

import json
from importlib import import_module

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

ROUNDS = (
    ("binding", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("strength", ("run", "policy", "score", "check")),
    ("trustshift", ("policy", "score", "check")),
    ("losslimit", ("policy", "verify")),
    ("uncertain", ("policy", "verify")),
    ("historycap", ("policy", "verify")),
    ("dispatch", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("dispatchgate", ("policy", "score", "verify")),
    ("singlebias", ("policy", "score", "verify")),
    ("slotread", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("slottrust", ("policy", "score", "verify")),
    ("slotrepeat", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("echo", ("data", "law", "policy", "score", "verify")),
    ("echotime", ("policy", "score", "verify")),
    ("canary", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("canaryjoint", ("policy", "score", "verify")),
    ("readback", ("policy", "score", "verify")),
    ("readref", ("policy", "score", "verify")),
    ("relaytest", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("relayflip", ("policy", "score", "verify")),
    ("agepairs", ("policy", "score", "verify")),
    ("probequality", ("law", "policy", "score", "verify")),
    ("probegroups", ("policy", "score", "verify")),
    ("anchorway", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("anchortrust", ("policy", "score", "verify")),
    ("anchorkey", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("anchorage", ("policy", "score", "verify")),
    ("livepair", ("policy", "score", "verify")),
    ("glass", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("glasspair", ("policy", "score", "verify")),
    ("glassfit", ("policy", "score", "verify")),
    ("transferpanel", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("commonflip", ("policy", "score", "verify")),
    ("roletrust", ("policy", "score", "verify")),
    ("rolepanel", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("langpair", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("directionref", ("policy", "score", "verify")),
    ("channelpilot", ("policy", "score", "verify")),
    ("plainbind", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("aliasbind", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("aliasaudit", ("policy", "score", "verify")),
    ("aliasdrift", ("policy", "score", "verify")),
    ("aliasgrid", ("policy", "score", "verify")),
    ("casewrite", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("casetransfer", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("exampleprobe", ("policy", "score", "verify")),
    ("iodelta", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("axisprobe", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("pairaudit", ("policy", "score", "verify")),
    ("unique", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("streamcheck", ("policy", "score", "verify")),
    ("gaugefix", ("policy", "score", "verify")),
    ("livereuse", ("policy", "score", "verify")),
    ("tagbank", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("sourceaudit", ("policy", "score", "verify")),
    ("tiehelp", ("policy", "score", "verify")),
    ("reliant", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("oneaudit", ("policy", "score", "verify")),
    ("farbank", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("noisyaudit", ("policy", "score", "verify")),
    ("orientfit", ("fit", "score", "verify")),
    ("orientuse", ("policy", "score", "verify")),
    ("freshtrust", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("freshgate", ("policy", "score", "verify")),
    ("followon", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("deferkeep", ("policy", "score", "verify")),
    ("reprobe", ("policy", "score", "verify")),
    ("blindpair", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("causecal", ("policy", "score", "verify")),
    ("causeuse", ("policy", "score", "verify")),
    ("softjoint", ("policy", "score", "verify")),
    ("querybank", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("querytrust", ("policy", "score", "verify")),
    ("channelsplit", ("policy", "score", "verify")),
    ("querylimit", ("policy", "score", "verify")),
    ("widefusion", ("policy", "score", "verify")),
    ("latepair", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("latetrust", ("policy", "score", "verify")),
    ("stopaudit", ("policy", "score", "verify")),
    ("guardedit", ("policy", "score", "verify")),
    ("repeatlate", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("repeattrust", ("policy", "score", "verify")),
    ("repeatstop", ("policy", "score", "verify")),
    ("gainpair", ("policy", "score", "verify")),
    ("useagain", ("policy", "score", "verify")),
    ("pricecal", ("policy", "score", "verify")),
    ("twinrisk", ("policy", "score", "verify")),
    ("valuelate", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("valuegrid", ("policy", "score", "verify")),
    ("writevalue", ("policy", "score", "verify")),
    ("livevalue", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("routelimit", ("policy", "score", "verify")),
    ("pairedops", ("policy", "score", "verify")),
    ("onebound", ("policy", "score", "verify")),
    ("queryshift", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("shiftbound", ("policy", "score", "verify")),
    ("shiftconflict", ("policy", "score", "verify")),
    ("softread", ("policy", "score", "verify")),
    ("retake", ("policy", "score", "verify")),
    ("reweigh", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("recommit", ("policy", "score", "verify")),
    ("twosided", ("policy", "score", "verify")),
    ("smallmix", ("policy", "score", "verify")),
    ("queryfit", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("fitcase", ("policy", "score", "verify")),
    ("fiveway", ("policy", "score", "verify")),
    ("spancheck", ("policy", "score", "verify")),
    ("grounded", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("stablefit", ("policy", "score", "verify")),
    ("conduct", ("policy", "score", "verify")),
    ("pairspan", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("breakpoint", ("policy", "score", "verify")),
    ("peercheck", ("policy", "score", "verify")),
    ("originprobe", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("monitorfit", ("policy", "score", "verify")),
    ("twinprobe", ("policy", "score", "verify")),
    ("ordercue", ("policy", "score", "verify")),
    ("ruleprobe", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("rulefactor", ("policy", "score", "verify")),
    ("ruletrust", ("policy", "score", "verify")),
    ("ruleonce", ("policy", "score", "verify")),
    ("rulefresh", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("ruletiming", ("policy", "score", "verify")),
    ("rulebatch", ("policy", "score", "verify")),
    ("ruletransfer", ("policy", "score", "verify")),
    ("forward", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("forwardhalf", ("policy", "score", "verify")),
    ("forwardsource", ("policy", "score", "verify")),
    ("forwardthird", ("policy", "score", "verify")),
    ("forwardguard", ("policy", "score", "verify")),
    ("forwardrisk", ("policy", "score", "verify")),
    ("keyuse", ("data", "qwen", "gemma", "policy", "score", "verify")),
    ("keycontrast", ("policy", "score", "verify")),
)
CAPTURES = {
    6880,
    6881,
    6885,
    6899,
    6900,
    6911,
    6912,
    6920,
    6921,
    6934,
    6935,
    6949,
    6950,
    6968,
    6969,
    6977,
    6978,
    6989,
    6990,
    7001,
    7002,
    7013,
    7014,
    7019,
    7020,
    7031,
    7032,
    7037,
    7038,
    7052,
    7053,
    7058,
    7059,
    7067,
    7068,
    7073,
    7074,
    7082,
    7083,
    7097,
    7098,
    7109,
    7110,
    7118,
    7119,
    7133,
    7134,
    7142,
    7143,
    7154,
    7155,
    7169,
    7170,
    7187,
    7188,
    7202,
    7203,
    7226,
    7227,
    7238,
    7239,
    7253,
    7254,
    7271,
    7272,
    7286,
    7287,
    7301,
    7302,
    7313,
    7314,
    7325,
    7326,
    7340,
    7341,
    7355,
    7356,
    7370,
    7371,
    7391,
    7392,
}


def compare(saved, computed):
    if saved.keys() != computed.keys():
        raise ValueError("Unexpected result fields")
    for key, actual in computed.items():
        expected = saved[key]
        x = np.asarray(actual)
        if x.shape != expected.shape or x.dtype.kind != expected.dtype.kind:
            raise ValueError(f"{key}: array type or shape changed")
        if x.dtype.kind == "f":
            if not np.isfinite(x).all() or not np.isfinite(expected).all():
                raise ValueError(f"Nonfinite {key}")
            np.testing.assert_allclose(x, expected, rtol=1e-10, atol=1e-10, err_msg=key)
        else:
            np.testing.assert_array_equal(x, expected, err_msg=key)


def replay():
    items = ((family, label) for family, names in ROUNDS for label in names)
    for n, (family, label) in enumerate(items, 6879):
        p = io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{family}-{label}.json"
        saved = io.load(p, PINS[n])
        meta = json.loads(p.read_text())
        if meta["run"] != n or not set(meta["sources"]).issubset(PINS.values()):
            raise ValueError(f"Incorrect source for R{n}")
        if n in CAPTURES:
            print(n, "verified saved model capture", len(saved))
            continue
        module = import_module(f"rtm_repair_{family}_{label}")
        info, computed = module.report()
        stored = {k: v for k, v in meta.items() if k != "raw"}
        if stored != json.loads(json.dumps(info, allow_nan=False)):
            raise ValueError(f"R{n} metadata differs")
        compare(saved, computed)
        print(n, "recomputed", len(saved))


if __name__ == "__main__":
    replay()
