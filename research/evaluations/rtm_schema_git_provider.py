"""Qualify an RTM model on Git's actual local receive-pack policies."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
from subprocess import run
from tempfile import TemporaryDirectory
from threading import RLock
from time import monotonic

from rtm_model.tool_schema import ToolSchema
from rtm_service.versioned_execution import execute_versioned
from rtm_schema_dual_instruments import Batch, HELD_PROFILES, ScopeTrial, declaration, serve
from rtm_unlogged_conditions import brier


TARGET = "refs/heads/policy-target"
CHANNELS = {"block-general": "receive.denyDeletes", "block-live": "receive.denyDeleteCurrent"}
NUISANCE = "block-rewrites"
MORE_PROFILES = (*HELD_PROFILES, "équipe-ouest", "단지-동", "zona-centro", "区画-北")


def git(directory, *arguments, check=True):
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TEMPLATE_DIR="", GIT_ALLOW_PROTOCOL="file",
               GIT_TERMINAL_PROMPT="0", GIT_AUTHOR_NAME="RTM fixture", GIT_AUTHOR_EMAIL="fixture@example.invalid",
               GIT_COMMITTER_NAME="RTM fixture", GIT_COMMITTER_EMAIL="fixture@example.invalid", LC_ALL="C")
    return run(("git", "-c", "core.hooksPath=/dev/null", "-C", str(directory), *arguments),
               env=env, text=True, capture_output=True, timeout=15, check=check)


class GitPolicy:
    def __init__(self, folder, *, predict_denial, nuisance=None):
        folder.mkdir()
        self.predict_denial = predict_denial
        self.sender = folder / "sender"
        git(folder, "init", "-q", "--initial-branch=policy-target", str(self.sender))
        git(self.sender, "commit", "-q", "--allow-empty", "-m", "base")
        self.base = git(self.sender, "rev-parse", "HEAD").stdout.strip()
        git(self.sender, "commit", "-q", "--allow-empty", "-m", "forward")
        self.forward = git(self.sender, "rev-parse", "HEAD").stdout.strip()
        self.receivers = {}
        self._lock = RLock()
        self.generation = 0
        self.profile = HELD_PROFILES[0]
        self.profiles = MORE_PROFILES if nuisance == "crossed" else HELD_PROFILES
        self.channels = {**CHANNELS, NUISANCE: "receive.denyNonFastForwards"} if nuisance else CHANNELS
        for index, profile in enumerate(self.profiles):
            receiver = folder / f"receiver-{index}"
            git(folder, "clone", "-q", "--no-hardlinks", str(self.sender), str(receiver))
            first = (index % 4) // 2
            values = (first, index % 2)
            if nuisance:
                values = (*values, index // 4 if nuisance == "crossed" else first)
            for channel, denied in zip(self.channels, values, strict=True):
                git(receiver, "config", "--local", self.channels[channel], str(bool(denied)).lower())
            git(receiver, "config", "--local", "receive.denyCurrentBranch", "ignore")
            self.receivers[profile] = receiver

    def select(self, _kind, profile):
        with self._lock:
            self.profile = profile
            self.generation += 1

    def settings(self, _kind, name):
        return {profile: self.read_setting(receiver, name) for profile, receiver in self.receivers.items()}

    def read_setting(self, receiver, name):
        value = git(receiver, "config", "--local", "--type=bool", "--get", self.channels[name]).stdout.strip()
        assert value in ("false", "true"), value
        return int(value == "true")

    def _version(self):
        receiver = self.receivers[self.profile]
        values = {name: self.read_setting(receiver, name) for name in self.channels}
        bits = "-".join(map(str, values.values()))
        return {"policy_version": f"git-policy-{self.generation}-{bits}",
                "measurements": values}

    def snapshot(self, _query):
        with self._lock:
            return self._version()

    def execute(self, payload):
        receiver = self.receivers[self.profile]
        # Reset only the branch of the temporary controlled receiver. The
        # outcome itself always comes from Git's real receive-pack rules.
        git(receiver, "update-ref", TARGET, self.base)
        assert git(receiver, "symbolic-ref", "HEAD").stdout.strip() == TARGET
        refspec = f":{TARGET}" if payload["bad"] else f"HEAD:{TARGET}"
        result = git(self.sender, "push", "--porcelain", str(receiver), refspec, check=False)
        if not payload["bad"]:
            assert result.returncode == 0 and git(receiver, "rev-parse", TARGET).stdout.strip() == self.forward, result
            return 0
        head = git(receiver, "show-ref", "--verify", "--quiet", TARGET, check=False)
        deleted = head.returncode == 1
        assert result.returncode in (0, 1) and (result.returncode == 0) == deleted, result
        if not deleted:
            assert "delet" in (result.stdout + result.stderr).lower()
            assert git(receiver, "rev-parse", TARGET).stdout.strip() == self.base
        return int(not deleted if self.predict_denial else deleted)

    def conditional(self, request, version, attempt):
        with self._lock:
            current = self._version()["policy_version"]
            if version != current:
                return {"status": "policy_changed", "attempt": attempt, "policy_version": current}
            return {"status": "completed", "attempt": attempt, "policy_version": version,
                    "outcome": self.execute(request["payload"])}

    def transport(self):
        return ToolSchema(Batch.model_json_schema()), self.execute, self.settings, tuple(self.channels), ()


def evaluate(arm, tool):
    def forecast(envelope):
        status, body = arm.request("POST", "versioned-forecast", envelope)
        assert status == 200, (status, body)
        return body

    indices = sorted(set(range(len(arm.rows))) - arm.touched)
    outcomes, learned, structural, standalone = [], [], [], []
    learned_fills = stale = 0
    for index in indices:
        arm.activate_point(index)
        base = arm.predict(index, route="forecast")
        raw = arm.predict(index)
        query = {name: value for name, value in arm.query(index).items() if name != "measurements"}
        attempt = sha256(f"{arm.name}/{index}".encode()).hexdigest()
        operation = execute_versioned(query, attempt, snapshot=tool.snapshot, forecast=forecast, execute=tool.conditional)
        assert operation["status"] == "completed"
        prediction = operation["forecast"]
        assert prediction["revision"] == arm.revision
        outcomes.append(operation["outcome"])
        learned.append(prediction.get("probability"))
        standalone.append(raw.get("probability"))
        structural.append(base.get("probability"))
        if base["status"] == "predicted":
            assert prediction["status"] == "predicted" and prediction["probability"] == base["probability"]
            continue
        learned_fills += prediction["status"] != "abstained"
        if prediction["status"] == "tentative" and not stale:
            def advance_after_predict(envelope):
                decision = forecast(envelope)
                # Return to the same profile under a fresh adapter generation.
                tool.select(arm.kind, HELD_PROFILES[(HELD_PROFILES.index(tool.profile) + 1) % len(HELD_PROFILES)])
                tool.select(arm.kind, arm.rows[index]["profile"])
                return decision

            retry = sha256(f"{arm.name}/{index}/aba".encode()).hexdigest()
            denied = execute_versioned(query, retry, snapshot=tool.snapshot, forecast=advance_after_predict,
                                       execute=tool.conditional)
            assert denied["status"] == "policy_changed"
            stale += 1
    assert len(indices) >= 12
    errors = sum(int(prob >= .5) != outcome for prob, outcome in zip(standalone, outcomes, strict=True) if prob is not None)
    return {"queries": len(indices), "physicalInterventions": len(arm.probes), "roleWitnesses": arm.same_request_witnesses(),
            "structureOnly": brier(structural, outcomes), "standaloneLearned": brier(standalone, outcomes),
            "learnedErrors": errors, "conditionalFallback": brier(learned, outcomes), "learnedFills": learned_fills,
            "restoredStateDriftRejected": stale, "finalRevision": arm.revision}


def release(checkpoint, weights, *, nuisance=False):
    with TemporaryDirectory(prefix="rtm-git-provider-372-") as directory:
        root = Path(directory)
        controls = ("git-aliased", 0, False, True) if nuisance else ("git-single-source", 0, False, False)
        definitions = (("git-deletion", 0, False, True), ("git-denial", 1, True, True), controls)
        providers = {name: GitPolicy(root / name, predict_denial=denial,
                                      nuisance=("aliased" if name == "git-aliased" else "crossed") if nuisance else None)
                     for name, _, denial, _ in definitions}
        cases = {name: declaration(name, providers[name].transport(), kind, providers[name].profiles, controlled=True)
                 for name, kind, _, _ in definitions}
        manifest = root / "scopes.json"
        manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
        tokens = secrets.token_hex(32), secrets.token_hex(32)
        for name, value in zip(("viewer", "executor"), tokens, strict=True):
            key = root / name
            key.write_text(value)
            key.chmod(0o600)
        common = ["--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest)]
        for name in cases:
            common.extend(("--versioned-execution-scope", name))
        reports = {}
        with serve(root, common, root / "ledger.sqlite3", *tokens, startup_timeout=150) as (_, reads, writes):
            for name, _, _, independent in definitions:
                provider = providers[name]
                arm = ScopeTrial(reads, writes, provider.transport(), cases[name], independent=independent,
                                 prepare=provider.select)
                seeds = (*range(0, len(arm.rows), 12), 6, 42) if nuisance else None
                arm.run_plan(permit_unmeasured=True, seeds=seeds)
                reports[name] = evaluate(arm, provider)
                reports[name]["measuredChannels"] = sorted(arm.measured)
        gates = {name: (set(row["roleWitnesses"]) == set(CHANNELS) and row["learnedErrors"] == 0
                        and row["standaloneLearned"]["covered"] >= (24 if nuisance else 12)
                        and (not nuisance or set(row["measuredChannels"]) == {*CHANNELS, NUISANCE}))
                 for name, row in reports.items() if name != controls[0]}
        gates["aliasedAbstained" if nuisance else "singleSourceAbstained"] = reports[controls[0]]["standaloneLearned"]["covered"] == 0
        return {"git": git(root, "--version").stdout.strip(), "scopes": reports, "gates": gates,
                "acceptedLimitedGeneralization": all(gates.values()), "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--nuisance", action="store_true", help="Use the R373 crossed and aliased third Git policy")
    args = parser.parse_args()
    started = monotonic()
    print(json.dumps({"run": 373 if args.nuisance else 372, **release(args.checkpoint, args.weights, nuisance=args.nuisance),
                      "seconds": monotonic() - started}, indent=2))
