import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import socket
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from test_rtm_service import Client, confirmed, operational_sample, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="rtm-service-smoke-") as directory:
        folder = Path(directory)
        ledger, backup = folder / "live.sqlite3", folder / "backup.sqlite3"
        token = secrets.token_hex(32)
        token_file = folder / "token"
        token_file.touch(mode=0o600)
        token_file.write_text(token + "\n")
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        base = [sys.executable, "-m", "rtm_service"]
        processes = []

        def start(database):
            with socket.socket() as temporary_port:
                temporary_port.bind(("127.0.0.1", 0))
                port = temporary_port.getsockname()[1]
            readiness = Client(port, token)
            start_at = monotonic()
            path = folder / f"server-{len(processes)}.log"
            with path.open("w") as logfile:
                process = subprocess.Popen([*base, "serve", "--port", str(port), "--db", str(database), "--checkpoint",
                                            str(args.checkpoint), "--token-file", str(token_file)], stdout=logfile,
                                           stderr=subprocess.STDOUT, env=environment)
            processes.append(process)
            while monotonic() - start_at < 150 and process.poll() is None:
                try:
                    if readiness.request("GET", "/readyz", auth=False)[0] == 200:
                        return Client(port, token, timeout=60), process, monotonic() - start_at
                except OSError:
                    pass
                sleep(0.25)
            raise RuntimeError(path.read_text())

        try:
            client, process, startup = start(ledger)
            path, scope, values, forecast, _ = confirmed(client, "smoke", discover=True)
            reference = result(194)["scores"]
            predictions, inference_times = [], []
            for index in range(len(reference["ledger"])):
                sample = operational_sample(index)
                started = monotonic()
                status, duration = client.request("POST", "/v1/operations/forecast", sample)
                inference_times.append(monotonic() - started)
                assert status == 200 and duration["status"] == "predicted"
                predictions.append(duration["total_seconds"])
            parity = max(abs(actual-expected) for actual, expected in zip(predictions, reference["reports"][0]["values"], strict=True))
            assert parity < 0.05, f"Prediction drift: {parity:.6f}s"
            operational_mae = mean(abs(value-row["seconds"]) for value, row in zip(predictions, reference["ledger"], strict=True))
            assert reference["controls"]["recent"] - operational_mae >= 10
            subprocess.run([*base, "backup", "--db", str(ledger), "--output", str(backup)], env=environment, check=True)
            process.kill()
            process.wait(timeout=20)
            restarted, restarted_process, restart = start(ledger)
            assert restarted.request("GET", path)[1] == scope
            before = monotonic()
            assert restarted.request("POST", path + "/forecast", {"values": values}) == (200, forecast)
            restart_forecast = monotonic() - before

            def health(_):
                before = monotonic()
                assert restarted.request("GET", "/healthz", auth=False)[0] == 200
                return (monotonic() - before) * 1000

            with ThreadPoolExecutor(max_workers=8) as threads:
                timings = sorted(threads.map(health, range(100)))
            assert len(timings) == 100
            restarted_process.terminate()
            restarted_process.wait(timeout=30)
            restored, _, restore = start(backup)
            assert restored.request("GET", path)[1] == scope
            before = monotonic()
            assert restored.request("POST", path + "/forecast", {"values": values}) == (200, forecast)
            restore_forecast = monotonic() - before
            raw = subprocess.check_output([*base, "audit", "--db", str(backup)], env=environment, text=True)
            assert json.loads(raw)["smoke"] == scope["revision"]
            print(json.dumps({"model": "Qwen3.5-0.8B-Base FP32", "actualTool": "json-decoder", "operationalParitySeconds": parity,
                              "operationalCases": len(predictions), "operationalMaeSeconds": operational_mae,
                              "forecastP95Seconds": sorted(inference_times)[(95*len(inference_times)+99)//100-1],
                              "instrumentSelected": "inspect-bytes",
                              "processRestartExact": True, "backupRestoredExact": True, "auditedEvents": scope["revision"],
                              "startupSeconds": startup, "restartSeconds": restart, "restoreSeconds": restore,
                              "restartFirstForecastSeconds": restart_forecast, "restoreFirstForecastSeconds": restore_forecast,
                              "healthRequests": len(timings), "healthP95Ms": timings[94]}, indent=2))
        except Exception:
            for log in sorted(folder.glob("server-*.log")):
                print(log.read_text()[-3000:], file=sys.stderr)
            raise
        finally:
            for worker in processes:
                if worker.poll() is None:
                    worker.terminate()
                try:
                    worker.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait(timeout=10)


if __name__ == "__main__":
    main()
