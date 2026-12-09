import assert from "node:assert/strict";
import {createHash} from "node:crypto";

export const digest = value => createHash("sha256").update(JSON.stringify(value)).digest();

export function encodeWord(word, width, bigEndian) {
  const bytes = Buffer.alloc(width);
  if (bigEndian) bytes.writeUIntBE(word, 0, width);
  else bytes.writeUIntLE(word, 0, width);
  return bytes;
}

export function decodeWord(bytes, flags) {
  const input = flags & 1 ? Buffer.from(bytes).reverse() : bytes;
  return flags & 2 ? input.readUIntBE(0, input.length) : input.readUIntLE(0, input.length);
}

export function decodeFailure(bytes, word, flags) {
  return Number(decodeWord(bytes, flags) !== word);
}

export function word16Payload(name, bigEndian, palindrome = false) {
  const fixture = digest(["rtm-word-codec-048", name]);
  const high = fixture[0];
  const low = palindrome ? high : (high + 1 + fixture[1] % 255) & 255;
  const word = (high << 8) + low;
  return {word, bytes: encodeWord(word, 2, bigEndian)};
}

export function word16Failure(name, flags, bigEndian, palindrome = false) {
  const {word, bytes} = word16Payload(name, bigEndian, palindrome);
  return decodeFailure(bytes, word, flags);
}

export function word16Episode(split, index, query, observe = word16Failure) {
  const id = `${split}-${index}`;
  const mode = index % 2;
  const rows = [0, 2].map(x => ({x, y: observe(`${id}-support-${x}`, x, mode)}));
  return {id, mode, query, rows, outcome: observe(`${id}-target`, query, mode)};
}

export function word32(name, family) {
  const [edge, middle, deltaA, deltaB] = digest(["rtm-word-scope-049", name]);
  const otherEdge = (edge + 1 + deltaA % 255) & 255;
  const otherMiddle = (middle + 1 + deltaB % 255) & 255;
  return Buffer.from([
    edge, middle, family === "symmetric" ? middle : otherMiddle,
    family === "different_edges" ? otherEdge : edge,
  ]).readUInt32BE();
}

export function reversalInvariant(bytes) {
  assert(Buffer.isBuffer(bytes) && bytes.length === 4, "uint32 scope input");
  return bytes[0] === bytes[3] && bytes[1] === bytes[2];
}
