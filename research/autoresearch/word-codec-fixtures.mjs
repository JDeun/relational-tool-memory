import {createHash} from "node:crypto";

export const digest = value => createHash("sha256").update(JSON.stringify(value)).digest();

export function encodeWord(word, width, bigEndian) {
  const bytes = Buffer.alloc(width);
  if (bigEndian) bytes.writeUIntBE(word, 0, width);
  else bytes.writeUIntLE(word, 0, width);
  return bytes;
}

export function decodeFailure(bytes, word, flags) {
  const input = flags & 1 ? Buffer.from(bytes).reverse() : bytes;
  const decoded = flags & 2 ? input.readUIntBE(0, input.length) : input.readUIntLE(0, input.length);
  return Number(decoded !== word);
}

export function word16Failure(name, flags, bigEndian, palindrome = false) {
  const fixture = digest(["rtm-word-codec-048", name]);
  const high = fixture[0];
  const low = palindrome ? high : (high + 1 + fixture[1] % 255) & 255;
  const word = (high << 8) + low;
  return decodeFailure(encodeWord(word, 2, bigEndian), word, flags);
}

export function word16Episode(split, index, query, observe = word16Failure) {
  const id = `${split}-${index}`;
  const mode = index % 2;
  const rows = [0, 2].map(x => ({x, y: observe(`${id}-support-${x}`, x, mode)}));
  return {id, mode, query, rows, outcome: observe(`${id}-target`, query, mode)};
}
