import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {fileURLToPath} from "node:url";
import {decodeWord} from "./word-codec-fixtures.mjs";

const fixtureScript = fileURLToPath(new URL("./csv-transfer-fixtures.py", import.meta.url));

export function restoreProbeBytes({contract, bytes, flags}) {
  if (contract === "word/read/v1") return decodeWord(bytes, flags);
  assert.equal(contract, "plain_csv/read/v1");
  const child = spawnSync(process.env.PYTHON ?? "python3", [fixtureScript, "restore-plain"], {
    input: JSON.stringify({source: bytes.toString("utf8"), flags}), encoding: "utf8",
  });
  if (child.error) throw child.error;
  assert.equal(child.status, 0, child.stderr);
  return JSON.parse(child.stdout);
}
