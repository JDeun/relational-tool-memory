import assert from "node:assert/strict";
import {spawnSync} from "node:child_process";
import {createPublicKey} from "node:crypto";
import {readFileSync, writeSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {openProbePublication} from "./probe-publication.mjs";
import {decodeWord} from "./word-codec-fixtures.mjs";

const {path, batch, target, trust, stop} = JSON.parse(readFileSync(0, "utf8"));
assert(/^(?:[0-9a-f]{2})+$/.test(target.bytes));
const bytes = Buffer.from(target.bytes, "hex");
const fixtureScript = fileURLToPath(new URL("./csv-transfer-fixtures.py", import.meta.url));

function restore({contract, flags}) {
  writeSync(2, "RTM_RESTORE_ATTEMPT\n");
  let output;
  if (contract === "word/read/v1") {
    output = decodeWord(bytes, flags);
  } else {
    assert.equal(contract, "plain_csv/read/v1");
    const child = spawnSync(process.env.PYTHON ?? "python3", [fixtureScript, "restore-plain"], {
      input: JSON.stringify({source: bytes.toString("utf8"), flags}), encoding: "utf8",
    });
    if (child.error) throw child.error;
    assert.equal(child.status, 0, child.stderr);
    output = JSON.parse(child.stdout);
  }
  if (stop === "before-commit") process.exit(73);
  return output;
}

const store = openProbePublication(path, createPublicKey(trust));
try {
  const result = store.execute(batch, {...target, bytes}, restore);
  if (stop === "after-commit" && result.status === "EXECUTED") process.exit(74);
  console.log(JSON.stringify(result));
} finally {
  store.close();
}
