import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {once} from "node:events";
import {captureCategories, plannedGroup, size} from "./freeze-environment-v1.mjs";
import {STATUS} from "./outcome-transfer-v0.1.mjs";

const labels = Object.keys(STATUS);
assert.equal(process.argv.length, 2, "only the public pilot seed is supported");
for (const split of ["train", "search"]) {
  for (let index = 0; index < size[split]; index++) {
    const seed = createHash("sha256").update(`rtm/m4-pilot/088/${split}/${index}`).digest("hex");
    const group = plannedGroup(split, index, seed);
    const observations = Array.from({length: group.manifest.calls}, (_, call) => {
      const x = captureCategories(group.capture(call));
      const {status} = group.evaluate(call);
      assert(status === null || labels.includes(status));
      return {x, y: status === null ? null : labels.indexOf(status)};
    });
    if (!process.stdout.write(`${JSON.stringify({manifest: group.manifest, observations})}\n`)) {
      await once(process.stdout, "drain");
    }
  }
}
