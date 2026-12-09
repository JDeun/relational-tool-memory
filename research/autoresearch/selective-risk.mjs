export function maximumCoverage(entries, riskGoal) {
  let coverage = 0, wrong = 0;
  for (const {mass, risk} of [...entries].sort((a, b) => a.risk - b.risk)) {
    const affordable = risk <= riskGoal ? mass :
      Math.min(mass, Math.max(0, riskGoal * coverage - wrong) / (risk - riskGoal));
    coverage += affordable;
    wrong += affordable * risk;
  }
  return {coverage, wrong};
}

export function allocate(estimated, target) {
  const acceptance = Array(estimated.length).fill(0);
  let remaining = maximumCoverage(estimated, target).coverage;
  const order = estimated.map((row, i) => ({...row, i})).sort((a, b) => a.risk - b.risk);
  for (let start = 0; start < order.length && remaining > 0;) {
    let end = start + 1;
    while (end < order.length && order[end].risk - order[start].risk <= 1e-12) end++;
    const tied = order.slice(start, end);
    const mass = tied.reduce((total, row) => total + row.mass, 0);
    const fraction = Math.min(1, remaining / mass);
    for (const {i} of tied) acceptance[i] = fraction;
    remaining -= fraction * mass;
    start = end;
  }
  return acceptance;
}

const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;

export function summarizeSelective(rows, riskGoal, coverageGoal) {
  const coverage = mean(rows.map(row => row.coverage));
  const wrong = mean(rows.map(row => row.wrong));
  const margins = rows.map(row => row.wrong - riskGoal * row.coverage);
  const margin = mean(margins);
  const standardError = (values, average) => Math.sqrt(values.reduce((sum, x) => sum + (x - average) ** 2, 0) /
    ((values.length - 1) * values.length));
  const coverageLower = coverage - 2 * standardError(rows.map(row => row.coverage), coverage);
  const marginUpper = margin + 2 * standardError(margins, margin);
  return {coverage, risk: coverage ? wrong / coverage : null, coverageLower, marginUpper,
    riskExceedance: rows.filter(row => row.wrong > riskGoal * row.coverage + 1e-12).length / rows.length,
    pass: coverageLower >= coverageGoal && marginUpper <= 0};
}
