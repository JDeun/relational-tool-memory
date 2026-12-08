import assert from "node:assert/strict";
import {closeSync, fsyncSync, linkSync, lstatSync, mkdtempSync, openSync,
  readFileSync, rmSync, writeFileSync} from "node:fs";
import {dirname, join} from "node:path";

// POSIX same-filesystem record installation, with no replacement of existing data.
function installRecord(path, bytes) {
  const parent = dirname(path);
  const draft = mkdtempSync(join(parent, ".rtm-record-"));
  const file = join(draft, "record");
  let created = true;
  try {
    const fd = openSync(file, "wx", 0o600);
    try {
      writeFileSync(fd, bytes, "utf8");
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    try {
      linkSync(file, path);
    } catch (error) {
      if (error.code !== "EEXIST") throw error;
      assert(lstatSync(path).isFile() && readFileSync(path, "utf8") === bytes, "record conflict");
      created = false;
    }
    const directory = openSync(parent, "r");
    try {
      fsyncSync(directory);
    } finally {
      closeSync(directory);
    }
    return created;
  } finally {
    rmSync(draft, {recursive: true, force: true});
  }
}

export {installRecord};
