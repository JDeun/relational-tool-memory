import assert from "node:assert/strict";
import {createPublicKey} from "node:crypto";
import {readFileSync, writeSync} from "node:fs";
import {openProbePublication} from "./probe-publication.mjs";
import {restoreProbeBytes} from "./probe-tool-reader.mjs";

const {path, batch, target, trust, stop} = JSON.parse(readFileSync(0, "utf8"));
assert(/^(?:[0-9a-f]{2})+$/.test(target.bytes));
const bytes = Buffer.from(target.bytes, "hex");

function restore({contract, flags}) {
  writeSync(2, "RTM_RESTORE_ATTEMPT\n");
  const output = restoreProbeBytes({contract, bytes, flags});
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
