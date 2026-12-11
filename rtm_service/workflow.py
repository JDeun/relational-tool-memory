from datetime import datetime, timezone
from statistics import median

from phase_relation_forecast import encode_time
from remaining_relation_forecast import remaining, series

from .memory import require, shape, text
from .model import result


class OperationalForecast:
    def __init__(self, model):
        policy = result(193)["scores"]
        confirmation = result(194)["scores"]
        if not policy["keep"] or not confirmation["keep"] or policy["probe"] != confirmation["probe"]:
            raise RuntimeError("Operational forecast policy did not pass both evaluations.")
        self.probe, self.weight = policy["probe"], policy["speedWeight"]
        self.history = [row for part in ("193-development", "193-cohort", "194-past") for row in series(result(part))[0]]
        self.model = model

    def __call__(self, body):
        shape(body, ("status", "as_of", "plan", "probe", "elapsed_seconds", "probe_seconds", "pull_request"))
        require(body["status"] in ("in_progress", "completed", "queued"), "Invalid operation status.")
        require(type(body["pull_request"]) is bool, "Invalid pull request flag.")
        names = body["plan"]
        require(isinstance(names, list) and 0 < len(names) <= 512, "Invalid operation plan length.")
        names = list(dict.fromkeys(text(name) for name in names))
        probe = text(body["probe"])
        elapsed, duration = body["elapsed_seconds"], body["probe_seconds"]
        require(type(elapsed) is int and type(duration) is int and 0 <= duration <= elapsed, "Invalid durations.")
        as_of = text(body["as_of"], 32)
        try:
            instant = datetime.strptime(as_of, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            require(False, "as_of must be a UTC timestamp at second precision.")
        require(instant <= datetime.now(timezone.utc), "Forecast cutoff cannot be in the future.")
        if body["status"] != "in_progress" or probe != self.probe or probe not in names or not 0 < elapsed <= 300:
            return {"status": "abstained", "reason": "probe_unavailable", "required_probe": self.probe}
        history = [row for row in self.history if row["end"] <= as_of]
        supported_probe = [row["actualPhases"][probe] for row in history if probe in row["actualPhases"]]
        if len(supported_probe) < 4:
            return {"status": "abstained", "reason": "insufficient_history"}
        estimate, depth = remaining(history, {"plan": names, "observed": {probe: (as_of, elapsed)},
                                             "actualPhases": {probe: duration}}, probe, self.weight)
        if not depth:
            return {"status": "abstained", "reason": "unsupported_plan"}
        point = (int(body["pull_request"]), int(duration <= median(supported_probe)), encode_time(estimate))
        return {"status": "predicted", "total_seconds": self.model.duration(point), "as_of": as_of, "supported_phases": depth}
