"""Probe only when it can change the decision. Test an unseen causal scope."""

import itertools
from collections import Counter, defaultdict

from massive_service import CAUSES, Receipt, Service, _classify, _develop, direct

NEW = ("cell", "union")
POLICIES = ("mlp", "direct")


def choose(method, model, receipt, probe, ws, fn):
    if method == "direct":
        return direct(receipt, probe, ws, fn)
    assert method == "mlp"
    same = [int(ws == receipt.space), int(fn == receipt.function)]
    return receipt.wire * _classify(model, [*same, probe.wire])


def active(method, model, fact, ws, fn, service):
    if not fact.wire:
        return 0, False
    proxy = (fact.function + 1) % service.width
    if proxy == fn:
        proxy = (proxy + 1) % service.width
    # Both prospective observations are hypothetical. No service access here.
    actions = [
        choose(method, model, fact, Receipt(fact.revision, 0, proxy, v), ws, fn)
        for v in (0, 1)
    ]
    if actions[0] == actions[1]:
        return actions[0], False
    probe = service.probe(fn)
    assert (probe.revision, probe.space, probe.function) == (fact.revision, 0, proxy)
    return actions[probe.wire], True


def adaptive(width, model):
    summary = {}
    events = []
    for method in POLICIES:
        counts = Counter()
        for anchor, cause in itertools.product(range(width), CAUSES):
            service = Service(width, anchor)
            for step in range(3):
                fact = service.change(cause, step != 1)
                reads = passed = 0
                before = service.probes
                for j in range(width * 2):
                    ws, fn = divmod(j, width)
                    guess, probe = active(method, model, fact, ws, fn, service)
                    ok = service.execute(ws, fn, guess)
                    reads |= int(probe) << j
                    passed |= int(ok) << j
                    counts["total"] += 1
                    counts["correct"] += int(ok)
                    counts["queries"] += int(probe)
                    counts["missed_skips"] += int(not probe and not ok)
                assert service.probes - before == reads.bit_count()
                events.append([method, anchor, cause, step, hex(reads), hex(passed)])
        summary[method] = dict(counts)
    return summary, events


def mask(width, anchor, cause):
    space = (1 << width) - 1
    function = (1 << anchor) | (1 << (width + anchor))
    return {
        "workspace": space,
        "function": function,
        "cell": space & function,
        "union": space | function,
    }[cause]


def scenario(width, anchor, cause):
    service = Service(width, anchor)
    # Materialize a new service revision for the cold-start challenge.
    value = mask(width, anchor, cause)
    service.revision = 1
    service.routes = [(value >> i) & 1 for i in range(2 * width)]
    return service


def hidden(width, model):
    summaries = {k: Counter() for k in (*POLICIES, "abstain")}
    evidence = []
    upper = ambiguous = total = 0
    for a in range(width):
        causes = CAUSES + NEW
        worlds = [scenario(width, a, c) for c in causes]
        bits = [mask(width, a, c) for c in causes]
        results = [{m: 0 for m in summaries} for _ in causes]
        withheld = [0] * len(causes)
        for j in range(2 * width):
            ws, fn = divmod(j, width)
            groups = defaultdict(list)
            for idx, service in enumerate(worlds):
                fact = service.read(0, a)
                proxy = service.probe(fn)
                groups[fact, proxy].append(idx)
                for method in POLICIES:
                    choice = choose(method, model, fact, proxy, ws, fn)
                    ok = service.execute(ws, fn, choice)
                    results[idx][method] |= int(ok) << j
            for members in groups.values():
                labels = Counter((bits[i] >> j) & 1 for i in members)
                total += len(members)
                upper += max(labels.values())
                if len(labels) > 1:
                    ambiguous += len(members)
                    # Even an oracle for all OTHER addresses could not resolve this.
                    assert len({bits[i] & ~(1 << j) for i in members}) == 1
                    for i in members:
                        withheld[i] |= 1 << j
                else:
                    decision = next(iter(labels))
                    for i in members:
                        ok = worlds[i].execute(ws, fn, decision)
                        results[i]["abstain"] |= int(ok) << j
        for index, cause in enumerate(causes):
            assert worlds[index].probes == 2 * width
            for method, passed in results[index].items():
                m = summaries[method]
                m["total"] += 2 * width
                m["correct"] += passed.bit_count()
                m["withheld"] += (
                    withheld[index].bit_count() if method == "abstain" else 0
                )
                m["disputed_hits"] += (passed >> (a + width)) & 1
                m["known" if cause in CAUSES else "novel"] += passed.bit_count()
            evidence.append(
                [
                    a,
                    cause,
                    hex(bits[index]),
                    hex(withheld[index]),
                    {k: hex(v) for k, v in results[index].items()},
                ]
            )
    return {
        "scores": {k: dict(v) for k, v in summaries.items()},
        "total": total,
        "ambiguous": ambiguous,
        "upper": upper,
        "events": evidence,
    }


def run_scope(width=55):
    model = _develop()["mlp"]
    methods, events = adaptive(width, model)
    return {
        "width": width,
        "adaptive": methods,
        "events": events,
        "hidden": hidden(width, model),
    }
