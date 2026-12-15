"""Match actual validator worlds and stress a diagnostic receipt's policy binding."""

import argparse
import gzip
import json
from collections import defaultdict
from contextlib import closing, contextmanager
from fractions import Fraction
from functools import lru_cache
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from statistics import mean
from threading import Thread

import rtm_diagnostic_route_revalidation as prior
from pydantic import Field
from rtm_source_reading_plan import confidence_interval

from rtm_model.tool_schema import ToolSchema

RUN = 529
NOMINAL = 1024
STALE_PER_GROUP = 192
STALE_ACCURACY = 9  # 3/8 of traces follow the active route.
SITES = NOMINAL + 2 * STALE_PER_GROUP
FAMILIES = len(prior.TOOLS)
REQUESTS = SITES * FAMILIES
NAMESPACE = "rtm/529/matched-native"
ACTIVE_EPOCH = 2
METHODS = (*prior.METHODS, "versionGuard")


class MatchedRequest(prior.Request):
    episode: int = Field(ge=0, lt=REQUESTS)


API = {**prior.API, "paths": {prior.ROUTE: {"post": {
    "requestBody": {"content": {"application/json": {"schema": MatchedRequest.model_json_schema()}}}}
}}}


@lru_cache(maxsize=SITES)
def site_population(site):
    if site < 512:
        group = "linked"
    elif site < 768:
        group = "imperfect"
    elif site < NOMINAL:
        group = "unbound"
    elif site < NOMINAL + STALE_PER_GROUP:
        group = "markedStale"
    else:
        group = "unmarkedStale"
    return prior.draw_world(NAMESPACE, site, group, prior.GROUPS.get(group, STALE_ACCURACY))


def world(episode):
    return site_population(episode // FAMILIES)


def transport_for(episode):
    site, family = divmod(episode, FAMILIES)
    return ("openapi", "mcp")[(site + family) % 2]


def resolve(*, episode, version, action, profile, sequence):
    population = world(episode)
    diagnostic_epoch = 1 if population[0] == "markedStale" else ACTIVE_EPOCH
    return prior.resolve_case(population, prior.TOOLS[episode % FAMILIES], NAMESPACE, episode=episode, version=version,
                              action=action, profile=profile, sequence=sequence, route_epoch=diagnostic_epoch)


def strategy_for(anchor):
    plans, table = prior.default_strategy(anchor)
    selected = "adaptive" if anchor["diagnosticEpoch"] == ACTIVE_EPOCH else "greedy"
    return {**plans, "versionGuard": plans[selected]}, table


@contextmanager
def persistent_http_tool(*, publication=API, provider=resolve, endpoint=prior.ROUTE):
    schema = ToolSchema.from_openapi(publication, endpoint, "post")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        wbufsize = 4096

        def reply(self, value, status=200):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/openapi.json":
                self.reply(publication)
            else:
                self.reply({}, 404)

        def do_POST(self):
            if self.path != endpoint:
                self.reply({}, 404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not schema.validator.is_valid(body):
                self.reply({}, 400)
                return
            self.reply(provider(**body))

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as connection:
                connection.request("GET", "/openapi.json")
                response = connection.getresponse()
                assert response.status == 200
                declared = ToolSchema.from_openapi(json.loads(response.read()), endpoint, "post")

                def execute(body):
                    assert declared.validator.is_valid(body)
                    connection.request("POST", endpoint, json.dumps(body), {"Content-Type": "application/json"})
                    result = connection.getresponse()
                    assert result.status == 200
                    return json.loads(result.read())

                yield execute
        finally:
            server.shutdown()
            worker.join()


def structural(value):
    if isinstance(value, dict):
        return {key: structural(item) for key, item in value.items() if key != "receipt"}
    if isinstance(value, list):
        return [structural(item) for item in value]
    return value


def probability_loss(row, method):
    return mean((p - receipt["rejected"]) ** 2
                for p, receipt in zip(row["arms"][method]["forecast"], row["held"], strict=True))


def decisions(row, method):
    arm = row["arms"][method]
    return tuple(arm[key] for key in ("first", "second", "forecast"))


def paired(sites, control, *, candidate="versionGuard"):
    shifts = [mean(probability_loss(row, control) - probability_loss(row, candidate) for row in site) for site in sites]
    return {"gain": mean(shifts), "interval": confidence_interval(shifts), "independentSites": len(shifts)}


def minimum_gain(record):
    return record["gain"] >= .01 and record["interval"][0] > 0


def summarize(rows):
    sites = defaultdict(list)
    for row in rows:
        sites[row["world"] // FAMILIES].append(row)
    assert len(sites) * FAMILIES == len(rows)
    discordant = []
    for site, block in sites.items():
        assert {row["tool"] for row in block} == set(prior.TOOLS)
        assert sum(row["transport"] == "openapi" for row in block) == FAMILIES // 2
        match = structural({key: value for key, value in block[0].items() if key not in ("world", "tool", "transport")})
        for row in block[1:]:
            other = structural({key: value for key, value in row.items() if key not in ("world", "tool", "transport")})
            if other != match:
                discordant.append(site)
                break

    nominal = [site for site in sites.values() if site[0]["group"] in prior.GROUPS]
    matched = [site for site in sites.values() if site[0]["group"] == "markedStale"]
    unknown = [site for site in sites.values() if site[0]["group"] == "unmarkedStale"]
    assert len(nominal) == NOMINAL and len(matched) == len(unknown) == STALE_PER_GROUP
    assert all(decisions(row, "versionGuard") == decisions(row, "adaptive") for site in (*nominal, *unknown) for row in site)
    assert all(decisions(row, "versionGuard") == decisions(row, "greedy") for site in matched for row in site)
    nominal_rows = [row for site in nominal for row in site]
    panels = {"nominal": nominal_rows}
    for key in ("tool", "transport", "group"):
        for value in sorted({row[key] for row in nominal_rows}):
            panels[value] = [row for row in nominal_rows if row[key] == value]
    panels.update(markedStale=[row for site in matched for row in site], unmarkedStale=[row for site in unknown for row in site])
    scores = {group: {arm: mean(probability_loss(row, arm) for row in selected) for arm in METHODS}
              for group, selected in panels.items()}
    gains = {arm: paired(nominal, arm) for arm in prior.CONTROLS}
    stale = paired(matched, "adaptive")
    unmarked = paired(unknown, "greedy")
    max_regression = max(scores[group]["versionGuard"] - scores[group]["greedy"]
                         for group in panels if group not in ("nominal", "markedStale", "unmarkedStale"))
    nominal_pass = all(minimum_gain(diff) for diff in gains.values()) and max_regression <= .005
    marked_pass = minimum_gain(stale)
    unmarked_pass = unmarked["gain"] >= -.005
    return {"brier": scores, "nominalGain": gains, "markedGain": stale, "unmarkedGain": unmarked,
            "nominalAccepted": nominal_pass, "markedAccepted": marked_pass, "unmarkedAccepted": unmarked_pass,
            "adopt": nominal_pass and marked_pass and unmarked_pass and not discordant,
            "maxNominalRegression": max_regression, "discordantSites": discordant,
            "actualCallsPerExecution": 2 * len(METHODS) + 10,
            "changedOnCorrection": sum(row["correction"]["changed"] for row in rows)}


def stale_risk(accuracy):
    states = list(prior.circuit(accuracy))
    _, plans, table = prior.calibrated(True)
    scores = {}
    for arm in ("adaptive", "greedy"):
        first, follow = plans[arm]
        total = Fraction()
        for signals, changed, weight in states:
            second = follow[signals[first]]
            total += weight * (table[first, signals[first], second, signals[second]] - changed) ** 2
        scores[arm] = float(Fraction(3, 4) * total / prior.mass(states))
    return {"unguardedExpectedBrier": scores["adaptive"], "directExpectedBrier": scores["greedy"],
            "guardedMarkedExpectedBrier": scores["greedy"], "guardedUnmarkedExpectedBrier": scores["adaptive"]}


def stress_preflight():
    return {"moderateFiveEighths": stale_risk(15), "heldThreeEighths": stale_risk(STALE_ACCURACY)}


def capture(calls, release):
    result = prior.capture(calls, REQUESTS, namespace=NAMESPACE, world_for=world, transport_for=transport_for,
                           strategy_for=strategy_for, summarize_rows=summarize, correction_arm="versionGuard")
    return {**result, "run": RUN, "release": release, "independentSites": SITES, "stalePreflight": stress_preflight()}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stdio", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--audit", help="Gzipped archive filename or '-' for standard input")
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        prior.stdio(resolve, structured=True, payload_model=MatchedRequest)
    elif args.preflight:
        print(json.dumps(stress_preflight(), sort_keys=True))
    elif args.release is None:
        parser.error("The evaluated release hash is required.")
    elif args.audit:
        import sys

        source = sys.stdin.buffer if args.audit == "-" else args.audit
        with gzip.open(source, "rt", encoding="utf-8") as stream:
            archived = json.load(stream)

        def actual(payload):
            return resolve(**payload)

        result = capture(dict.fromkeys(("openapi", "mcp"), actual), args.release)
        assert result == archived
        print(json.dumps({"auditedSites": result["independentSites"], "seals": result["seal"]}, sort_keys=True))
    else:
        with persistent_http_tool() as http, prior.mcp_tool(__file__, structured=True) as mcp:
            result = capture({"openapi": http, "mcp": mcp}, args.release)
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
