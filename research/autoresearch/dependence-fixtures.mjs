import assert from "node:assert/strict";
import {csvFixtures, scopedCsv} from "./csv-relation.mjs";
import {fit} from "./model.mjs";
import {word16Episode} from "./word-codec-fixtures.mjs";

export const recordingNoise = 1 / 8;

function outcomes(name, model, cases) {
  const labels = cases.map(item => {
    const orientation = model.vote({x: item.query, y: 0});
    const aligned = item.rows.map(row => model.vote(row) ^ orientation);
    assert(aligned.every(vote => vote === item.outcome), "controlled relation scope");
    return item.outcome;
  });
  return {name, mask: model.selected, labels};
}

export function dependentFixtures() {
  const wordTraining = Array.from({length: 48}, (_, i) => word16Episode("train", i, i % 3));
  const wordTest = Array.from({length: 32}, (_, i) => word16Episode("test", i, 3));
  const csv = csvFixtures();
  return {decoders: {word: (wordTraining.length + wordTest.length) * 3, csv: csv.readerCalls},
    families: [outcomes("word", fit(wordTraining, 64), wordTest),
      outcomes("plain_csv", scopedCsv(csv.training).regular, csv.test.filter(row => !row.quotePresent))]};
}
